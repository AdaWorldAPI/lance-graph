//! Calling a registered method over a resident table: register, admit,
//! prepare, evaluate the WHEN, run the DO. Lab harness over existing public
//! API; every check and every fold is the shipped code's.
//!
//! The table is handed over as borrowed lanes with one presence plane. Field
//! 0 must be a `U32` lane, and it is the only field a guard names.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Focus, Frame, FrameStore, Guards};
use lance_graph_dt64::{
    AlgebraRef, Arg, BasisDigest, BindStore, ClassSchema, CoordSpace, Effect, Extent, LaneAddr,
    LaneBinding, LaneRefusal, LaneRequest, LaneSource, MethodBinding, MethodId, MethodRef,
    PresenceSource, Refusal, RouteAt, SchemaRev,
};
use lance_graph_mask_risc::{execute_into, Foreign, LaneRef, Out, Planes, Scratch};
use lance_graph_quack::set::{lower_set, SetLowered};
use lance_graph_quack::{lower, Agg, Mask, Query};
use lance_graph_r2il::binding::{
    prepare_gated, run_gated, ExecPermit, ExecRefusal, FieldLanes, Gate, Prepared, R2ilLens,
    Receipt, Resolution,
};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, HARDCODED, POLYFILL, POLYFILL_LENS,
};
use lance_graph_r2il::FoldDialect;

use super::{READER, REV};

pub const CLASS: u32 = super::MEMBER;
pub const AT: u16 = 2;
pub const FOCUS: Focus = Focus { revision: 1 };
pub const LENS: R2ilLens = R2ilLens {
    lens: POLYFILL_LENS,
    schema_rev: REV,
};
/// `Extent::DR64_CUBE` reserves 64 field positions.
pub const N_FIELDS: usize = 64;
/// Where a method leaves its answer: the last field.
pub const ANSWER: u8 = 63;
const ROWS: CoordSpace = CoordSpace {
    population: 1,
    coordinates: 1,
};

pub struct View {
    class: Vec<FieldRef>,
    lens: Vec<FieldRef>,
}

impl View {
    /// The properties, then positions for a method's values.
    fn new(properties: &[&str]) -> Self {
        let mut class: Vec<_> = properties
            .iter()
            .map(|n| FieldRef::new(format!("lab:{n}"), *n))
            .collect();
        class.extend(
            (class.len()..N_FIELDS).map(|i| FieldRef::new(format!("lab:t{i}"), format!("t{i}"))),
        );
        let lens = POLYFILL
            .iter()
            .map(|w| FieldRef::new(format!("lab:polyfill/{}", w.aliases[0]), w.aliases[0]))
            .collect();
        View { class, lens }
    }
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        match class {
            c if u32::from(c) == CLASS >> 16 => &self.class,
            HARDCODED => &self.lens,
            _ => &[],
        }
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        (lens == POLYFILL_LENS).then_some(self.lens.as_slice())
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// A table's own lanes, lent as the class's first fields.
pub struct Lending<'a> {
    pub lanes: Vec<LaneRef<'a>>,
    pub present: Option<&'a [u64]>,
    pub rows: usize,
    frames: &'a FrameStore,
    basis: BasisDigest,
}

impl LaneSource for Lending<'_> {
    type Lane<'s>
        = LaneRef<'s>
    where
        Self: 's;
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, _f: &Frame) -> Option<LaneAddr> {
        (class == CLASS && rev == REV && usize::from(field) < self.lanes.len()).then(|| LaneAddr {
            space: ROWS,
            lane: field.into(),
            scope: READER,
        })
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == REV).then_some(self.basis)
    }
    fn borrow(&self, a: &LaneAddr) -> Option<LaneRef<'_>> {
        self.lanes.get(usize::from(a.lane)).copied()
    }
    fn frames(&self) -> &FrameStore {
        self.frames
    }
}

impl PresenceSource for Lending<'_> {
    fn borrow_presence(&self, _a: &LaneAddr) -> Option<&[u64]> {
        self.present
    }
}

pub fn word(target: u8, name: &str, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word: position_of(name).unwrap(),
        },
        args,
    }
}

pub struct World {
    pub store: BindStore,
    pub view: View,
    pub route: RouteAt,
}

fn schema() -> ClassSchema {
    ClassSchema {
        schema_rev: REV,
        field_count: N_FIELDS,
        extent: Extent::DR64_CUBE,
    }
}

#[derive(Debug, PartialEq)]
pub enum CallRefusal {
    Lane(LaneRefusal),
    Exec(ExecRefusal),
}

impl From<LaneRefusal> for CallRefusal {
    fn from(r: LaneRefusal) -> Self {
        CallRefusal::Lane(r)
    }
}

impl From<ExecRefusal> for CallRefusal {
    fn from(r: ExecRefusal) -> Self {
        CallRefusal::Exec(r)
    }
}

impl World {
    /// A store holding one class with these properties and methods.
    pub fn register(properties: &[&str], methods: Vec<MethodBinding>) -> Result<World, Refusal> {
        let (mut store, view) = (BindStore::new(), View::new(properties));
        store.declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())?;
        store.register(&view, CLASS, schema(), methods)?;
        let version = store.route(AT, CLASS)?;
        Ok(World {
            store,
            view,
            route: RouteAt {
                position: AT,
                version,
            },
        })
    }

    /// Register the bound class a second time with other methods.
    pub fn register_again(&mut self, methods: Vec<MethodBinding>) -> Result<(), Refusal> {
        self.store.register(&self.view, CLASS, schema(), methods)
    }

    pub fn lending<'a>(
        &self,
        lanes: Vec<LaneRef<'a>>,
        present: &'a [u64],
        frames: &'a FrameStore,
    ) -> Lending<'a> {
        let rows = match lanes[0] {
            LaneRef::U32(l) => l.len(),
            _ => panic!("field 0 is a u32 lane"),
        };
        Lending {
            lanes,
            present: Some(present),
            rows,
            frames,
            basis: BasisDigest::registered(&self.view, CLASS, REV).unwrap(),
        }
    }

    pub fn method(&self, id: u32) -> MethodRef {
        self.store.method_ref(CLASS, MethodId(id)).unwrap()
    }

    /// Bind `fields` of the class over what `source` lends now.
    pub fn bind(
        &self,
        source: &Lending<'_>,
        fields: &WideFieldMask,
    ) -> Result<LaneBinding, LaneRefusal> {
        self.store.bind_lanes(
            &self.view,
            source.frames,
            source,
            LaneRequest {
                route: self.route,
                rev: REV,
                fields,
                frame: &source.frames.seal(),
                scope: READER,
                selection: ROWS,
            },
        )
    }

    pub fn plan(&self, frames: &FrameStore, r: &MethodRef) -> Result<Prepared, ExecRefusal> {
        let guards = Guards {
            frame: frames.seal(),
            focus: FOCUS,
            scope: READER,
        };
        prepare_gated(
            &self.store,
            &self.view,
            LENS,
            &Resolution {
                method: r,
                schema_rev: REV,
                route: (self.route.version, AT),
                guards: &guards,
            },
            frames,
            (FOCUS, READER),
        )
    }

    /// Run a prepared plan over what `source` lends now. The caller names no
    /// lane and no plane: the fields come from the admitted method.
    pub fn run(&self, source: &Lending<'_>, plan: &Prepared) -> Result<Receipt, CallRefusal> {
        self.run_as(source, plan, std::slice::from_ref(plan.method()), None)
    }

    pub fn run_as(
        &self,
        source: &Lending<'_>,
        plan: &Prepared,
        permitted: &[MethodRef],
        gate_of: Option<&MethodRef>,
    ) -> Result<Receipt, CallRefusal> {
        let bound = self
            .store
            .admit(plan.method())
            .map_err(ExecRefusal::Binding)?;
        let when = bound.when.as_ref().unwrap();
        let binding = self.bind(source, &bound.reads)?;
        let mut at = [None; N_FIELDS];
        let (mut lanes, mut masks, mut nullable) = (Vec::new(), Vec::new(), Vec::new());
        for lent in binding.borrow_all_present_bound(&self.store, source.frames, source)? {
            let (field, lane, plane) = lent?;
            at[usize::from(field)] = Some(lanes.len() as u16);
            nullable.push((u16::from(field), Mask(masks.len() as u16)));
            lanes.push(lane);
            masks.push(plane);
        }

        // WHEN: the rows where the registered guard is TRUE.
        let SetLowered::Filter(set) = lower_set(&when.expr, when.logic).unwrap() else {
            panic!("a filter")
        };
        assert_eq!(set.lanes(), [0], "a guard names field 0 only");
        let program = lower(&Query {
            filter: set.where_true(set.lanes(), &nullable).unwrap(),
            agg: Agg::Rows,
        })
        .unwrap();
        let mut fires = vec![0u64; source.rows.div_ceil(64)];
        let planes = Planes {
            n_rows: source.rows,
            masks: &masks,
            lanes: &lanes,
        };
        let mut scratch = Scratch::for_program(&program, source.rows).unwrap();
        execute_into(
            &program,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::Mask(&mut fires),
        )
        .unwrap();

        // DO.
        let planes = Planes {
            n_rows: source.rows,
            masks: &[&fires],
            lanes: &lanes,
        };
        let foreign = Foreign::NONE;
        let gate = Gate {
            plane: 0,
            guard: gate_of.unwrap_or(plan.method()).guard.clone().unwrap(),
        };
        Ok(run_gated(
            plan,
            &self.store,
            source.frames,
            (FOCUS, READER),
            &ExecPermit {
                methods: permitted.to_vec(),
            },
            FieldLanes { lanes: &at },
            &mut FoldDialect::new(&planes, &foreign),
            &gate,
        )?)
    }

    pub fn call(&self, source: &Lending<'_>, id: u32) -> i64 {
        let plan = self.plan(source.frames, &self.method(id)).unwrap();
        answer(&self.run(source, &plan).unwrap())
    }
}

pub fn answer(r: &Receipt) -> i64 {
    r.output.values.iter().find(|v| v.0 == ANSWER).unwrap().1
}
