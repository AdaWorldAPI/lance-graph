//! `action` — the **DO arm** of the OGAR IR: `ActionDef` (static declaration) +
//! `ActionInvocation` (dynamic fire). The Perdurant complement of the Endurant
//! field-set: where `class_view`/`codegen_manifest` carry a class's *state* and
//! *method signatures* (THINK), this carries its *functional actions* (DO).
//!
//! Sourced from the SPO harvest's `has_function` rows (the Perdurant methods)
//! and shaped per OGAR `OGAR-AST-CONTRACT.md` §1. An `ActionInvocation` rides
//! the canonical [`crate::orchestration::UnifiedStep`] envelope to a
//! [`crate::kanban::ExecTarget`] (native / jit / **SurrealQL** / elixir) — it is
//! NOT a per-crate endpoint.
//!
//! # OGAR inheritance (classid → ClassView)
//!
//! A class's DO surface is **its own actions plus its parents'**, minus
//! overrides — the same `classid → ClassView` inheritance the field-set uses.
//! [`ActionDef::overrides`] names a parent-class action this one supersedes;
//! [`effective_actions`] composes the inherited set. No adapter carries its own
//! action table; the harvest IS the manifest (mirrors
//! [`crate::codegen_manifest`]).
//!
//! # The commit gate (RBAC + MUL) — why an action does not fire freely
//!
//! A DO action mutates an external domain consumer (odoo-rs / openproject /
//! woa-rs / tesseract-rs), so it is high-stakes. [`ActionInvocation::commit_via`]
//! is the one gate (decision ACTION-GATE, 2026-10-20: option A, fail closed).
//! It advances `Pending → Committed` **only if** the definition matches the
//! invocation, the action's [`ActionAccess`] is satisfied (`Public`, or
//! `Restricted(role)` with that role held AND granted by the [`ClassRbac`]
//! registry), the state guard holds, AND the MUL impact assessment
//! ([`crate::mul::GateDecision`]) is `Flow`. A `Hold` keeps it `Pending`
//! (escalate / re-assess), a `Block` `Cancelled`, and an unauthorized actor
//! `Failed`.
//!
//! Every [`ActionDef`] declares its access explicitly: there is no default,
//! and no absent value that could mean "everyone". [`ActionInvocation::commit`]
//! is a legacy entry point that delegates into `commit_via` with no grant
//! registry, so it can never authorize a `Restricted` action.
//!
//! `Committed` means the gate admitted the action. It says nothing about
//! whether the effect executed or durably landed.

use crate::auth::ActorContext;
use crate::canonical_node::NodeGuid;
use crate::kanban::ExecTarget;
use crate::mul::GateDecision;

/// Lifecycle state of an [`ActionInvocation`] (OGAR `ActionStateKind`).
///
/// `Pending → Committed | Failed | Cancelled`. The terminal states are sticky.
/// Maps onto the Rubicon commit boundary: an action is `Pending` until the
/// cycle decides the result sound (RBAC + MUL pass), then it commits OUT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ActionState {
    /// Declared/fired, not yet adjudicated (or `Hold`-escalated).
    #[default]
    Pending = 0,
    /// RBAC-authorized + MUL `Flow` — dispatched to the external consumer.
    Committed = 1,
    /// RBAC-unauthorized (or runtime failure).
    Failed = 2,
    /// MUL `Block` — impact judged unsound, refused.
    Cancelled = 3,
}

impl ActionState {
    /// Whether this is a terminal (non-`Pending`) state.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        !matches!(self, ActionState::Pending)
    }
}

/// A `KausalSpec::StateGuard` on an [`ActionDef`] — the action fires only when
/// `field` holds `value`. `const`-constructible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateGuard {
    /// The field name guarded.
    pub field: &'static str,
    /// The value `field` must hold for the action to be eligible.
    pub value: &'static str,
}

/// Who may invoke an [`ActionDef`] — declared explicitly on every definition.
///
/// There is deliberately no `Default`: an action whose authority was never
/// declared does not compile. `Public` skips the role requirement only; the
/// definition match, state guard and MUL impact checks still apply.
///
/// A definition with no declared access is refused by the type system:
///
/// ```compile_fail
/// use lance_graph_contract::action::{ActionDef, ActionAccess};
/// use lance_graph_contract::kanban::ExecTarget;
/// const UNDECLARED: ActionDef = ActionDef {
///     predicate: "action_cancel",
///     object_class: 0x0A1E_0001,
///     exec: ExecTarget::Native,
///     guard: None,
///     overrides: None,
/// };
/// ```
///
/// and there is no permissive default to fall back on:
///
/// ```compile_fail
/// use lance_graph_contract::action::ActionAccess;
/// let _ = ActionAccess::default();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActionAccess {
    /// Declared open to every actor. Still subject to the definition match,
    /// the state guard and the MUL impact gate.
    Public,
    /// Requires the named role, held by the actor AND granted on the class for
    /// this action by the [`ClassRbac`] registry. An empty role name is
    /// contradictory metadata and is refused.
    Restricted(&'static str),
}

/// DO arm — **static** action declaration (one per handler / transition), the
/// Perdurant sibling of [`crate::codegen_manifest::MethodSig`]. All fields are
/// `&'static`/`Copy` so a generated `const ACTIONS: &[ActionDef] = &[..]`
/// compiles — the action-axis manifest the consumer repos emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActionDef {
    /// Event / handler name — the `has_function` method (e.g. `"action_confirm"`).
    pub predicate: &'static str,
    /// The acted-upon class (OGAR classid).
    pub object_class: u32,
    /// Where the action's work runs (native / jit / SurrealQL / elixir).
    pub exec: ExecTarget,
    /// Optional `KausalSpec::StateGuard`: fire only when `field == value`.
    pub guard: Option<StateGuard>,
    /// Who may invoke this action, declared explicitly. Checked by
    /// [`ActionInvocation::commit_via`] against the [`ClassRbac`] registry.
    pub access: ActionAccess,
    /// Fully-qualified parent-class action this overrides (OGAR `classid →
    /// ClassView` inheritance), if any. `None` = a fresh action.
    pub overrides: Option<&'static str>,
}

impl ActionDef {
    /// Whether this action overrides a parent-class action (OGAR inheritance).
    /// Mirrors [`crate::codegen_manifest::MethodSig::is_override`].
    #[must_use]
    pub const fn is_override(&self) -> bool {
        self.overrides.is_some()
    }
}

/// One class's action manifest, keyed by classid — the action-axis sibling of
/// [`crate::codegen_manifest::ClassMethods`]. Generated downstream; the Core
/// provides the type + the (inheritance-aware) lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassActions {
    /// The OGAR classid this manifest belongs to.
    pub classid: u32,
    /// The class's own actions (a generated `const` table).
    pub actions: &'static [ActionDef],
}

/// Resolve a classid to its OWN action manifest within a generated `registry`
/// (zero-fallback: an unregistered classid resolves to no actions, never a
/// panic — mirrors [`crate::codegen_manifest::methods_for`]).
#[must_use]
pub fn actions_for(registry: &[ClassActions], classid: u32) -> &'static [ActionDef] {
    registry
        .iter()
        .find(|entry| entry.classid == classid)
        .map_or(&[], |entry| entry.actions)
}

/// Compose a class's **effective** DO surface via OGAR inheritance: the
/// `parent` class's actions, then the `child`'s, with a child action of the
/// same `predicate` **overriding** the parent's. This is the `classid →
/// ClassView` inheritance applied to the action axis — a class inherits its
/// parents' actions and may supersede them, exactly as it inherits fields.
///
/// Returns an owned `Vec` (resolution, not `const`): parent-only actions first
/// (in order), each replaced in place if the child redefines its `predicate`,
/// then the child's net-new actions appended.
#[must_use]
pub fn effective_actions(parent: &[ActionDef], child: &[ActionDef]) -> Vec<ActionDef> {
    // Precondition: predicates are unique WITHIN each class's action table (the
    // harvest is the manifest — a duplicate predicate is a generator bug). The
    // merge below is also defensively dedup'd so a stray duplicate never
    // double-dispatches; the assert surfaces the generator bug in debug.
    debug_assert!(
        !has_duplicate_predicate(parent) && !has_duplicate_predicate(child),
        "effective_actions: each ActionDef slice must have unique predicates per class"
    );
    let mut out: Vec<ActionDef> = Vec::with_capacity(parent.len() + child.len());
    // Parent actions, each overridden by a same-predicate child if present.
    // Emit each predicate at most once (first occurrence within parent wins).
    for p in parent {
        if out.iter().any(|e| e.predicate == p.predicate) {
            continue; // duplicate predicate already emitted
        }
        match child.iter().find(|c| c.predicate == p.predicate) {
            Some(c) => out.push(*c),
            None => out.push(*p),
        }
    }
    // Child net-new actions (predicate not already emitted), deduped.
    for c in child {
        if out.iter().any(|e| e.predicate == c.predicate) {
            continue;
        }
        out.push(*c);
    }
    out
}

/// Whether `defs` contains two actions with the same `predicate` (a per-class
/// uniqueness violation — the harvest should never produce one).
fn has_duplicate_predicate(defs: &[ActionDef]) -> bool {
    defs.iter()
        .enumerate()
        .any(|(i, a)| defs[..i].iter().any(|b| b.predicate == a.predicate))
}

/// DO arm — **dynamic** invocation (one per fire). Carries the lifecycle, the
/// S2.5 SoA cycle stamp, and the dedup/provenance keys.
///
/// **`Clone`, NOT `Copy`** (deliberate): this is a one-shot lifecycle carrier
/// whose `commit` mutates `state`/`emitted_at_millis` in place. `Copy` would let
/// a caller commit a *copy* and silently lose the mutation on the original (and
/// mint duplicate-`idempotency_key` fires) — so duplication must be an explicit
/// `.clone()` at the call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionInvocation {
    /// The acted-upon class (OGAR classid) — with `predicate`, identifies the
    /// [`ActionDef`] this realizes. Equals `object_instance.classid()`.
    pub object_class: u32,
    /// The realized action's `has_function` name.
    pub predicate: &'static str,
    /// The specific instance acted on — the **full canonical [`NodeGuid`]**, not
    /// a bare identity tail. It carries the `classid`, HHTL prefix, `family`
    /// basin, and `identity`, so a consumer reconstructs the exact target with
    /// no truncation or basin ambiguity. (A bare `u32` tail would panic the
    /// 24-bit assert or alias two basins; the external-mutation egress must not
    /// drop the key.)
    pub object_instance: NodeGuid,
    /// Lifecycle state.
    pub state: ActionState,
    /// SoA cycle-ownership stamp (S2.5) — the mailbox `current_cycle` that
    /// precipitated this fire, so a dispatched action is tied to its cycle.
    pub cycle: u32,
    /// Idempotency key — dedups re-fires of the same logical action.
    pub idempotency_key: u64,
    /// Trace id for provenance.
    pub trace_id: u64,
    /// HLC emit stamp (set on commit); `None` while `Pending`.
    pub emitted_at_millis: Option<u64>,
}

impl ActionInvocation {
    /// Construct a fresh `Pending` invocation.
    ///
    /// `object_instance` is the full canonical [`NodeGuid`] of the target; its
    /// `classid()` must equal `object_class` (debug-asserted — the def-match
    /// keys on `object_class`, the address on the GUID, and they must agree).
    #[must_use]
    pub fn pending(
        object_class: u32,
        predicate: &'static str,
        object_instance: NodeGuid,
        cycle: u32,
        idempotency_key: u64,
        trace_id: u64,
    ) -> Self {
        debug_assert_eq!(
            object_instance.classid(),
            object_class,
            "object_instance GUID classid must match object_class"
        );
        Self {
            object_class,
            predicate,
            object_instance,
            state: ActionState::Pending,
            cycle,
            idempotency_key,
            trace_id,
            emitted_at_millis: None,
        }
    }

    /// Legacy entry point: delegates into [`ActionInvocation::commit_via`]
    /// with **no grant registry**.
    ///
    /// Decision ACTION-GATE (2026-10-20) makes `commit_via` the only
    /// authoritative path. An [`ActorContext`] carries role names but no
    /// grants, so this method cannot establish authority: every
    /// [`ActionAccess::Restricted`] action is refused (`Failed`), whatever
    /// roles `actor` claims. An [`ActionAccess::Public`] action goes through
    /// the same definition, guard and MUL checks as in `commit_via`.
    ///
    /// `actor` is kept only so existing callers compile; it confers nothing.
    /// Migrate callers to `commit_via` with the real [`ClassRbac`] registry.
    #[deprecated(
        note = "ACTION-GATE: commit_via is the only authoritative gate; this refuses every Restricted action"
    )]
    pub fn commit(
        &mut self,
        def: &ActionDef,
        actor: &ActorContext,
        impact: &GateDecision,
        guard_field_value: Option<&str>,
        now_millis: u64,
    ) -> ActionState {
        self.commit_via(
            def,
            &NoGrantRegistry,
            &actor.actor_id,
            impact,
            guard_field_value,
            now_millis,
        )
    }
}

/// The registry the legacy [`ActionInvocation::commit`] hands to `commit_via`:
/// it knows no actor and grants nothing, so it can never authorize a
/// `Restricted` action. It is not a policy, only the absence of one.
struct NoGrantRegistry;

impl ClassRbac for NoGrantRegistry {
    fn actor_roles(&self, _actor: ActorId<'_>) -> &[crate::rbac::RoleId] {
        &[]
    }
    fn grant_permits(&self, _role: crate::rbac::RoleId, _class: u32, _op: &Operation) -> bool {
        false
    }
}

use crate::rbac::{ActorId, ClassRbac, Operation};

impl ActionInvocation {
    /// The action gate: adjudicate a `Pending` action against its
    /// [`ActionDef`], its declared [`ActionAccess`], the state guard and the
    /// MUL impact gate, in that order.
    ///
    /// `guard_field_value` is the current value of `def.guard.field` on the
    /// target instance, supplied by the caller (the Core holds no object state
    /// — `I-VSA-IDENTITIES`); `None` when unknown. It is consulted only when
    /// `def.guard` is `Some`.
    ///
    /// Order and outcomes:
    /// - terminal state → returned unchanged (sticky; not re-adjudicated).
    /// - `def` does not identify THIS invocation (`object_class`/`predicate`
    ///   mismatch) → `Failed`; authority is never judged against an unrelated
    ///   definition.
    /// - access: `Public` → no role needed. `Restricted(role)` → the actor must
    ///   hold `role` AND the registry must grant `Act { predicate }` on the
    ///   class for it, else `Failed`. `Restricted("")` → `Failed`
    ///   (contradictory metadata).
    /// - state guard present and unsatisfied or unknown → `Cancelled`.
    /// - MUL `Flow` → `Committed` (`emitted_at_millis` stamped); `Hold` → stays
    ///   `Pending`; `Block` → `Cancelled`.
    ///
    /// `Committed` is admission only, not a durable landing.
    ///
    /// **No `is_admin` bypass**: this method does NOT grant
    /// unconditional access to admins. An actor claiming administrative privilege
    /// must hold a role whose grant explicitly permits
    /// `Operation::Act { action: def.predicate }` on `def.object_class`. This is
    /// deliberate: the `ClassRbac` surface is the authoritative grant registry;
    /// out-of-band bypass is not modelled here.
    pub fn commit_via<R: ClassRbac>(
        &mut self,
        def: &ActionDef,
        rbac: &R,
        actor_id: ActorId<'_>,
        impact: &GateDecision,
        guard_field_value: Option<&str>,
        now_millis: u64,
    ) -> ActionState {
        // Sticky terminal — already adjudicated, not re-adjudicated.
        if self.state.is_terminal() {
            return self.state;
        }
        // Def-match: the def MUST identify THIS invocation before any policy check.
        // Judging an unrelated def's access would authorize via the wrong policy.
        if def.object_class != self.object_class || def.predicate != self.predicate {
            self.state = ActionState::Failed;
            return self.state;
        }
        // Access — explicit on every def. Resolve `ok` to bool BEFORE mutating
        // `self.state` (borrow hygiene).
        let ok = match def.access {
            ActionAccess::Public => true,
            ActionAccess::Restricted(required_role) => {
                !required_role.is_empty()
                    && rbac.actor_roles(actor_id).iter().any(|&r| {
                        r == required_role
                            && rbac.grant_permits(
                                r,
                                def.object_class,
                                &Operation::Act {
                                    action: def.predicate,
                                },
                            )
                    })
            }
        };
        if !ok {
            self.state = ActionState::Failed;
            return self.state;
        }
        // State guard — fire only when `field == value` (P2).
        // An unsatisfied or unknown guarded state refuses the fire (Cancelled, not Failed).
        if let Some(g) = def.guard {
            if guard_field_value != Some(g.value) {
                self.state = ActionState::Cancelled;
                return self.state;
            }
        }
        // MUL impact assessment — mirrors `commit` exactly.
        self.state = match impact {
            GateDecision::Flow => {
                self.emitted_at_millis = Some(now_millis);
                ActionState::Committed
            }
            GateDecision::Hold { .. } => ActionState::Pending,
            GateDecision::Block { .. } => ActionState::Cancelled,
        };
        self.state
    }
}

#[cfg(test)]
mod commit_via_tests {
    //! ACTION-GATE acceptance matrix (decision 2026-10-20 §4). Every case runs
    //! through `commit_via`, the one gate; the legacy `commit` cases at the end
    //! show it cannot authorize a `Restricted` action.
    use super::*;
    use crate::mul::{FlowState, TrustTexture};

    const CLASS: u32 = 0x0A1E_0001;
    const OTHER_CLASS: u32 = 0x0A1E_0002;

    // Minimal ClassRbac test double: a fixed grant table.
    struct TestRbac {
        // (role, object_class, action_predicate) triples that are permitted
        grants: Vec<(&'static str, u32, &'static str)>,
        // actor_id -> roles
        actor_roles_map: Vec<(&'static str, Vec<&'static str>)>,
    }

    impl ClassRbac for TestRbac {
        fn actor_roles<'a>(&'a self, actor_id: ActorId<'_>) -> &'a [&'static str] {
            for (id, roles) in &self.actor_roles_map {
                if *id == actor_id {
                    return roles.as_slice();
                }
            }
            &[]
        }
        fn grant_permits(&self, role: &'static str, object_class: u32, op: &Operation) -> bool {
            match op {
                Operation::Act { action } => self
                    .grants
                    .iter()
                    .any(|&(r, c, a)| r == role && c == object_class && a == *action),
                _ => false,
            }
        }
    }

    fn inst(identity: u32) -> NodeGuid {
        NodeGuid::new(CLASS, 0, 0, 0, 0, identity)
    }

    /// Restricted, guarded on `state == draft`.
    const CONFIRM: ActionDef = ActionDef {
        predicate: "action_confirm",
        object_class: CLASS,
        exec: ExecTarget::SurrealQl,
        guard: Some(StateGuard {
            field: "state",
            value: "draft",
        }),
        access: ActionAccess::Restricted("sales_manager"),
        overrides: None,
    };

    /// Explicitly Public, unguarded.
    const CANCEL: ActionDef = ActionDef {
        predicate: "action_cancel",
        object_class: CLASS,
        exec: ExecTarget::SurrealQl,
        guard: None,
        access: ActionAccess::Public,
        overrides: None,
    };

    /// Explicitly Public, guarded on `state == draft`.
    const PUBLIC_GUARDED: ActionDef = ActionDef {
        predicate: "action_draft_note",
        object_class: CLASS,
        exec: ExecTarget::SurrealQl,
        guard: Some(StateGuard {
            field: "state",
            value: "draft",
        }),
        access: ActionAccess::Public,
        overrides: None,
    };

    fn hold() -> GateDecision {
        GateDecision::Hold {
            texture: TrustTexture::Overconfident,
            flow: FlowState::Transition,
        }
    }

    fn block() -> GateDecision {
        GateDecision::Block {
            texture: TrustTexture::Uncertain,
            flow: FlowState::Transition,
        }
    }

    /// u1 holds sales_manager, granted action_confirm on CLASS.
    fn granted() -> TestRbac {
        TestRbac {
            grants: vec![("sales_manager", CLASS, "action_confirm")],
            actor_roles_map: vec![("u1", vec!["sales_manager"])],
        }
    }

    fn run(
        def: &ActionDef,
        rbac: &TestRbac,
        actor: &str,
        guard: Option<&str>,
    ) -> (ActionState, ActionInvocation) {
        let mut inv = ActionInvocation::pending(CLASS, def.predicate, inst(1), 5, 1, 1);
        let state = inv.commit_via(def, rbac, actor, &GateDecision::Flow, guard, 2000);
        (state, inv)
    }

    // ── Restricted ──────────────────────────────────────────────────────────

    #[test]
    fn restricted_with_role_and_grant_commits() {
        let (state, inv) = run(&CONFIRM, &granted(), "u1", Some("draft"));
        assert_eq!(state, ActionState::Committed);
        assert_eq!(inv.emitted_at_millis, Some(2000));
    }

    #[test]
    fn restricted_actor_without_any_role_fails() {
        let (state, inv) = run(&CONFIRM, &granted(), "stranger", Some("draft"));
        assert_eq!(state, ActionState::Failed);
        assert_eq!(inv.emitted_at_millis, None);
    }

    #[test]
    fn restricted_role_held_but_not_granted_fails() {
        let rbac = TestRbac {
            grants: vec![],
            actor_roles_map: vec![("u1", vec!["sales_manager"])],
        };
        assert_eq!(
            run(&CONFIRM, &rbac, "u1", Some("draft")).0,
            ActionState::Failed
        );
    }

    #[test]
    fn restricted_grant_for_another_action_fails() {
        let rbac = TestRbac {
            grants: vec![("sales_manager", CLASS, "action_cancel")],
            actor_roles_map: vec![("u1", vec!["sales_manager"])],
        };
        assert_eq!(
            run(&CONFIRM, &rbac, "u1", Some("draft")).0,
            ActionState::Failed
        );
    }

    #[test]
    fn restricted_grant_on_another_class_fails() {
        let rbac = TestRbac {
            grants: vec![("sales_manager", OTHER_CLASS, "action_confirm")],
            actor_roles_map: vec![("u1", vec!["sales_manager"])],
        };
        assert_eq!(
            run(&CONFIRM, &rbac, "u1", Some("draft")).0,
            ActionState::Failed
        );
    }

    #[test]
    fn restricted_granted_role_other_than_the_required_one_fails() {
        // u1 holds a granted role, but not the one the action names.
        let rbac = TestRbac {
            grants: vec![("viewer", CLASS, "action_confirm")],
            actor_roles_map: vec![("u1", vec!["viewer"])],
        };
        assert_eq!(
            run(&CONFIRM, &rbac, "u1", Some("draft")).0,
            ActionState::Failed
        );
    }

    /// Contradictory metadata reachable at run time: an empty role name. A
    /// registry that holds an empty role and grants it must still not admit.
    #[test]
    fn restricted_with_empty_role_name_is_refused() {
        let def = ActionDef {
            access: ActionAccess::Restricted(""),
            ..CONFIRM
        };
        let rbac = TestRbac {
            grants: vec![("", CLASS, "action_confirm")],
            actor_roles_map: vec![("u1", vec![""])],
        };
        assert_eq!(run(&def, &rbac, "u1", Some("draft")).0, ActionState::Failed);
    }

    /// Admin is an ordinary role: granted admin passes only where the action
    /// requires admin; an actor id of "admin" confers nothing.
    #[test]
    fn admin_is_a_role_not_a_bypass() {
        let def = ActionDef {
            access: ActionAccess::Restricted("admin"),
            ..CONFIRM
        };
        let rbac = TestRbac {
            grants: vec![("admin", CLASS, "action_confirm")],
            actor_roles_map: vec![("admin_user", vec!["admin"])],
        };
        assert_eq!(
            run(&def, &rbac, "admin_user", Some("draft")).0,
            ActionState::Committed
        );
        let rbac_no_grants = TestRbac {
            grants: vec![],
            actor_roles_map: vec![("admin", vec!["admin"])],
        };
        assert_eq!(
            run(&CONFIRM, &rbac_no_grants, "admin", Some("draft")).0,
            ActionState::Failed
        );
    }

    // ── Public ──────────────────────────────────────────────────────────────

    /// Public skips the role requirement only: an actor unknown to the
    /// registry is admitted when the remaining checks pass.
    #[test]
    fn public_admits_an_actor_unknown_to_the_registry() {
        let empty = TestRbac {
            grants: vec![],
            actor_roles_map: vec![],
        };
        assert_eq!(
            run(&CANCEL, &empty, "stranger", None).0,
            ActionState::Committed
        );
    }

    #[test]
    fn public_still_applies_the_state_guard() {
        let empty = TestRbac {
            grants: vec![],
            actor_roles_map: vec![],
        };
        assert_eq!(
            run(&PUBLIC_GUARDED, &empty, "stranger", Some("sent")).0,
            ActionState::Cancelled
        );
        assert_eq!(
            run(&PUBLIC_GUARDED, &empty, "stranger", None).0,
            ActionState::Cancelled
        );
        assert_eq!(
            run(&PUBLIC_GUARDED, &empty, "stranger", Some("draft")).0,
            ActionState::Committed
        );
    }

    #[test]
    fn public_still_applies_the_definition_match() {
        // An action_confirm invocation adjudicated against the Public cancel def.
        let mut inv = ActionInvocation::pending(CLASS, "action_confirm", inst(1), 5, 1, 1);
        let empty = TestRbac {
            grants: vec![],
            actor_roles_map: vec![],
        };
        let state = inv.commit_via(&CANCEL, &empty, "stranger", &GateDecision::Flow, None, 1);
        assert_eq!(state, ActionState::Failed);
        assert_eq!(inv.emitted_at_millis, None);
    }

    #[test]
    fn public_still_applies_the_mul_gate() {
        let empty = TestRbac {
            grants: vec![],
            actor_roles_map: vec![],
        };
        let mut held = ActionInvocation::pending(CLASS, "action_cancel", inst(1), 5, 1, 1);
        assert_eq!(
            held.commit_via(&CANCEL, &empty, "x", &hold(), None, 1),
            ActionState::Pending
        );
        let mut blocked = ActionInvocation::pending(CLASS, "action_cancel", inst(1), 5, 1, 1);
        assert_eq!(
            blocked.commit_via(&CANCEL, &empty, "x", &block(), None, 1),
            ActionState::Cancelled
        );
    }

    // ── Guard, MUL, sticky ──────────────────────────────────────────────────

    #[test]
    fn restricted_and_granted_still_needs_the_guard() {
        assert_eq!(
            run(&CONFIRM, &granted(), "u1", Some("sent")).0,
            ActionState::Cancelled
        );
        assert_eq!(
            run(&CONFIRM, &granted(), "u1", None).0,
            ActionState::Cancelled
        );
    }

    #[test]
    fn mul_hold_stays_pending_and_block_cancels() {
        let rbac = granted();
        let mut held = ActionInvocation::pending(CLASS, "action_confirm", inst(1), 5, 1, 1);
        assert_eq!(
            held.commit_via(&CONFIRM, &rbac, "u1", &hold(), Some("draft"), 1),
            ActionState::Pending
        );
        assert_eq!(held.emitted_at_millis, None);
        let mut blocked = ActionInvocation::pending(CLASS, "action_confirm", inst(1), 5, 1, 1);
        assert_eq!(
            blocked.commit_via(&CONFIRM, &rbac, "u1", &block(), Some("draft"), 1),
            ActionState::Cancelled
        );
    }

    #[test]
    fn terminal_states_are_sticky() {
        let rbac = granted();
        let (_, mut inv) = run(&CONFIRM, &rbac, "u1", Some("draft"));
        assert_eq!(
            inv.commit_via(&CONFIRM, &rbac, "u1", &block(), Some("draft"), 3000),
            ActionState::Committed
        );
        assert_eq!(inv.emitted_at_millis, Some(2000), "stamp not overwritten");

        // A failed invocation stays failed even when later presented with a grant.
        let (_, mut failed) = run(&CONFIRM, &rbac, "stranger", Some("draft"));
        assert_eq!(
            failed.commit_via(
                &CONFIRM,
                &rbac,
                "u1",
                &GateDecision::Flow,
                Some("draft"),
                3000
            ),
            ActionState::Failed
        );
        assert_eq!(failed.emitted_at_millis, None);
    }

    // ── Legacy `commit` ─────────────────────────────────────────────────────

    fn actor_with(roles: &[&str]) -> ActorContext {
        // TenantId = u64 (crate::sla); 0 = default tenant.
        ActorContext::new(
            "u1".to_string(),
            0,
            roles.iter().map(|s| s.to_string()).collect(),
        )
    }

    /// The legacy path cannot authorize a Restricted action: an `ActorContext`
    /// claiming exactly the required role is still refused, because no grant
    /// registry stands behind it.
    #[test]
    #[allow(deprecated)]
    fn legacy_commit_never_authorizes_restricted() {
        let mut inv = ActionInvocation::pending(CLASS, "action_confirm", inst(1), 5, 1, 1);
        let state = inv.commit(
            &CONFIRM,
            &actor_with(&["sales_manager", "admin"]),
            &GateDecision::Flow,
            Some("draft"),
            1,
        );
        assert_eq!(state, ActionState::Failed);
        assert_eq!(inv.emitted_at_millis, None);
    }

    /// Through the legacy path a Public action is judged by the same remaining
    /// checks as in `commit_via`.
    #[test]
    #[allow(deprecated)]
    fn legacy_commit_runs_public_through_the_same_gate() {
        let any = actor_with(&[]);
        let mut ok = ActionInvocation::pending(CLASS, "action_cancel", inst(1), 5, 1, 1);
        assert_eq!(
            ok.commit(&CANCEL, &any, &GateDecision::Flow, None, 1),
            ActionState::Committed
        );
        let mut guarded = ActionInvocation::pending(CLASS, "action_draft_note", inst(1), 5, 1, 1);
        assert_eq!(
            guarded.commit(&PUBLIC_GUARDED, &any, &GateDecision::Flow, Some("sent"), 1),
            ActionState::Cancelled
        );
        let mut held = ActionInvocation::pending(CLASS, "action_cancel", inst(1), 5, 1, 1);
        assert_eq!(
            held.commit(&CANCEL, &any, &hold(), None, 1),
            ActionState::Pending
        );
        let mut mismatched = ActionInvocation::pending(CLASS, "action_confirm", inst(1), 5, 1, 1);
        assert_eq!(
            mismatched.commit(&CANCEL, &any, &GateDecision::Flow, None, 1),
            ActionState::Failed
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `const`-constructibility — the exact shape a generated
    /// `const ACTIONS: &[ActionDef]` emits (mirrors the `MethodSig` guard).
    const SALE_ORDER_ACTIONS: &[ActionDef] = &[
        ActionDef {
            predicate: "action_confirm",
            object_class: 0x0A1E_0001,
            exec: ExecTarget::SurrealQl,
            guard: Some(StateGuard {
                field: "state",
                value: "draft",
            }),
            access: ActionAccess::Restricted("sales_manager"),
            overrides: None,
        },
        ActionDef {
            predicate: "action_cancel",
            object_class: 0x0A1E_0001,
            exec: ExecTarget::SurrealQl,
            guard: None,
            access: ActionAccess::Public,
            overrides: None,
        },
    ];

    const REGISTRY: &[ClassActions] = &[ClassActions {
        classid: 0x0A1E_0001,
        actions: SALE_ORDER_ACTIONS,
    }];

    #[test]
    fn const_action_manifest_constructs_and_resolves() {
        assert_eq!(actions_for(REGISTRY, 0x0A1E_0001).len(), 2);
        assert!(
            actions_for(REGISTRY, 0xDEAD).is_empty(),
            "unregistered classid → no actions (zero-fallback)"
        );
        assert_eq!(SALE_ORDER_ACTIONS[0].exec, ExecTarget::SurrealQl);
    }

    #[test]
    fn ogar_inheritance_child_overrides_parent_by_predicate() {
        let parent = &[
            ActionDef {
                predicate: "action_confirm",
                object_class: 0x01,
                exec: ExecTarget::Native,
                guard: None,
                access: ActionAccess::Public,
                overrides: None,
            },
            ActionDef {
                predicate: "message_post",
                object_class: 0x01,
                exec: ExecTarget::Native,
                guard: None,
                access: ActionAccess::Public,
                overrides: None,
            },
        ];
        let child = &[
            // overrides the parent's action_confirm
            ActionDef {
                predicate: "action_confirm",
                object_class: 0x02,
                exec: ExecTarget::SurrealQl,
                guard: None,
                access: ActionAccess::Restricted("sales_manager"),
                overrides: Some("parent::action_confirm"),
            },
            // net-new
            ActionDef {
                predicate: "action_done",
                object_class: 0x02,
                exec: ExecTarget::SurrealQl,
                guard: None,
                access: ActionAccess::Public,
                overrides: None,
            },
        ];
        let eff = effective_actions(parent, child);
        assert_eq!(eff.len(), 3, "confirm(overridden) + message_post + done");
        let confirm = eff
            .iter()
            .find(|a| a.predicate == "action_confirm")
            .unwrap();
        assert_eq!(
            confirm.object_class, 0x02,
            "child's action_confirm overrides the parent's"
        );
        assert_eq!(confirm.access, ActionAccess::Restricted("sales_manager"));
        // inherited unchanged
        assert!(eff
            .iter()
            .any(|a| a.predicate == "message_post" && a.object_class == 0x01));
        // net-new appended
        assert!(eff.iter().any(|a| a.predicate == "action_done"));
    }
}
