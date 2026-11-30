//! D-DRMC-4: cross-layer *contract* fixture, no proof engine or write path.
//! The single-operand recipe offer has no certifier for any law shape, so it
//! refuses with `NoCertifiedCompiler` (the one certified law, reassociation of
//! a DR64 chain, goes through `relcomp::certify_reassociation`); ACT-R arbitration runs on the census
//! eligibility alone and never on a proof.
use dr_math_binding_probe::{
    Axis, AxisKind, BoundDr64, Focus, FrameRevisions, FrameStore, Guards, MethodSignature, Operand,
    Scope, bind_dr64,
    population::observe_focus,
    recipe::{
        Backend, Capability, CompiledReference, LawReference, LawShape, Primitive, RecipeRefusal,
        admit_recipe,
    },
};
use lance_graph_act_r::{
    LANES, Lanes, Refusal as ArbitrationRefusal, Snapshot, W0, arbitrate, witness_matches,
};
use lance_graph_contract::class_view::{ClassId, ClassView, ComputeEdge, compute_dag_topo_order};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};

static COMPUTED_ROLES: [ComputeEdge; 1] = [ComputeEdge {
    target: 1,
    inputs: &[0],
}];
struct FixtureClass {
    fields: [FieldRef; 2],
}
impl FixtureClass {
    fn new() -> Self {
        Self {
            fields: [
                FieldRef::new("urn:fixture:memberOf", "memberOf"),
                FieldRef::new("urn:fixture:effectiveRoles", "effectiveRoles"),
            ],
        }
    }
}
impl ClassView for FixtureClass {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == 7 { &self.fields } else { &[] }
    }
    fn template(&self, _: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _: ClassId) -> u8 {
        0
    }
    fn compute_dag(&self, class: ClassId) -> &[ComputeEdge] {
        if class == 7 { &COMPUTED_ROLES } else { &[] }
    }
}
const FOCUS: Focus = Focus { revision: 12 };
const SCOPE: Scope = Scope { id: 13 };

fn signature(method: u16) -> MethodSignature {
    MethodSignature::presence(
        7,
        method,
        Axis {
            class: 7,
            kind: AxisKind::Identity,
        },
        Axis {
            class: 7,
            kind: AxisKind::Property,
        },
    )
}
fn store() -> FrameStore {
    FrameStore::new(FrameRevisions {
        source: 9,
        relation_map: 10,
        coordinates: 11,
    })
}
fn bind<'a>(st: &FrameStore, m: MethodSignature, rows: &'a [u64; 64]) -> BoundDr64<'a> {
    let at = Guards {
        frame: st.seal(),
        focus: FOCUS,
        scope: SCOPE,
    };
    bind_dr64(
        st,
        m,
        m,
        &at,
        (FOCUS, SCOPE),
        Operand {
            rows,
            validity: None,
        },
    )
    .unwrap()
}
const ABI: u32 = 3;
fn law() -> LawReference {
    LawReference {
        id: 42,
        revision: 1,
        shape: LawShape::for_method(signature(1), Primitive::CountViolations),
    }
}
fn compiled(backend: Backend) -> CompiledReference {
    CompiledReference {
        law: law(),
        compiled_digest: [2; 32],
        compiler_revision: 1,
        target_abi: ABI,
        backend,
    }
}

#[test]
fn class_dependency_to_mathematical_offer_to_act_r_proposal_has_no_effect_path() {
    let view = FixtureClass::new();
    assert_eq!(compute_dag_topo_order(view.compute_dag(7)), Some(vec![1]));
    let st = store();
    // Gamma and R are different bits: R holds the selected pair and one more.
    let mut selected = [0u64; 64];
    selected[2] = 1u64 << 17;
    let mut relation = [0u64; 64];
    relation[2] = (1u64 << 17) | (1u64 << 18);
    assert_ne!(selected, relation);
    let g = bind(&st, signature(2), &selected);
    let r = bind(&st, signature(1), &relation);
    let report = observe_focus(&st, &g, &r).unwrap();
    let checked = report.universal_on_focus().unwrap();
    assert_eq!(
        (
            checked.eligible,
            checked.true_pairs,
            checked.false_pairs,
            checked.unknown_pairs
        ),
        (1, 1, 0, 0)
    );

    // Every metadata check passes; this single-operand path has no certifier.
    assert_eq!(
        admit_recipe(
            r.clone(),
            Primitive::CountViolations,
            law(),
            compiled(Backend::R2ilMaskRisc),
            ABI,
            Capability::PureMathematics,
        )
        .unwrap_err(),
        RecipeRefusal::NoCertifiedCompiler
    );

    // ACT-R consumes external eligibility only. No action executor or write.
    // The snapshot version comes from the bound frame, not a second literal.
    let observed = Snapshot {
        thought_address: 77,
        witness_version: r.frame.revisions().source,
    };
    // One production with no W coordinate: it is W0.
    let lane = 1u64 << W0;
    let mut utility = [0f32; LANES];
    let mut activation = [0f32; LANES];
    utility[usize::from(W0)] = 0.7;
    activation[usize::from(W0)] = 0.4;
    let candidate = Lanes {
        present: lane,
        eligible: if checked.false_pairs == 0 { lane } else { 0 },
        evaluated: lane,
        utility: &utility,
        activation: &activation,
    };
    let decision = arbitrate(observed, &candidate).unwrap();
    assert_eq!(decision.lane, W0);
    assert!(witness_matches(&decision, observed));

    let moved = Snapshot {
        thought_address: 77,
        witness_version: observed.witness_version + 1,
    };
    // Eligibility was evaluated at `observed`, not at `moved`: no lane is
    // marked evaluated for the moved state.
    let at_moved = Lanes {
        evaluated: 0,
        ..candidate
    };
    assert_eq!(
        arbitrate(moved, &at_moved),
        Err(ArbitrationRefusal::StaleCandidate { lane: W0 })
    );
}

#[test]
fn class_declares_a_dependency_not_permission_to_write() {
    let view = FixtureClass::new();
    assert_eq!(view.compute_dag(7)[0].inputs, &[0]);
    let st = store();
    let mut selected = [0u64; 64];
    selected[2] = 1u64 << 17;
    let b = bind(&st, signature(1), &selected);
    assert_eq!(
        admit_recipe(
            b,
            Primitive::CountViolations,
            law(),
            compiled(Backend::ResidentDr64Simd),
            ABI,
            Capability::EffectfulAction
        )
        .unwrap_err(),
        RecipeRefusal::EffectRequiresSeparateAuthorization
    );
}
