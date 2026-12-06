//! Certification as a CausalEdge64 register over the W thought lanes.
//!
//! One register per operator site of the main subgraph, in the lance-context
//! `Verdicts` shape: index `w` is the thought (the candidate realization,
//! [`Lane`]), the value at `w` is one CE64 word, and presence is a mask over
//! W (`judged`), so a lane that does not apply at a site is absent, never a
//! zero verdict. W0 is the givens: the LiteRT reference output.
//!
//! # Declared reading of a certification word
//!
//! CE64 fixes where the bits are; this is what they mean in this register.
//!
//! | bits | field | reading here |
//! |---|---|---|
//! | 0..7 | S | operator site index in the main subgraph |
//! | 8..15 | P | TFLite `BuiltinOperator` code |
//! | 16..23 | O | first output tensor index (low byte) |
//! | 24..31 | frequency | equal cells / compared cells |
//! | 32..39 | confidence | `w / (w + 1)`, `w` = compared cells (NARS evidence) |
//! | 46..49 | inference mantissa | `Revision` once a second stratum was pooled |
//! | 53..58 | W | the lane |
//! | 59..60 | Topology2 | `Direct`: the operator ran on the reference's own inputs. `IndirectKnown`: observed only through a chain of known operators the reference does not expose (a WHILE body) |
//! | 61..63 | Certification3 | below |
//!
//! Certification levels, decided from the pooled cell counts:
//!
//! - `Open`: compared, nothing equal.
//! - `Associated`: some cells equal.
//! - `Related`: every cell within the declared tolerance ([`TOLERANCE_CODES`]
//!   for integer outputs, [`TOLERANCE_F32`] for float).
//! - `Supports`: every compared cell bit-identical, in every stratum (input line).
//! - `Causes`: `Supports`, and an intervention on this site (realizing it by
//!   a lane that is not `Supports` there) changes the end-to-end output. The
//!   intervention is a do() on one site with everything else held.
//!
//! Selecting is the ABI filter `(word & care) == pattern` over the register
//! ([`SiteRegister::filter`]), not an argmax.

use causal_edge::edge::{CausalEdge64, InferenceType};
use causal_edge::layout::{SPARE_MASK, SPARE_SHIFT};
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Gen, EpistemicState5, Topology2};

use crate::exec::Prepared;
use crate::lanes::{Lane, LaneHook, LutStats};
use crate::model::{Builtin, DType};
use crate::resident::{Resident9, Transitions};
use crate::value::{Data, KResult, Value};

/// W lanes: the 6-bit W coordinate.
pub const LANES: usize = 64;
/// `Related` tolerance for integer outputs, in codes.
pub const TOLERANCE_CODES: f64 = 1.0;
/// `Related` tolerance for float outputs, absolute.
pub const TOLERANCE_F32: f64 = 1e-4;

/// Cell counts for one lane at one site, pooled over strata.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Tally {
    pub equal: u64,
    pub total: u64,
    pub max_abs: f64,
    pub strata: u32,
    pub float: bool,
}

impl Tally {
    fn add(&mut self, o: Tally) {
        self.equal += o.equal;
        self.total += o.total;
        self.max_abs = self.max_abs.max(o.max_abs);
        self.strata += o.strata;
        self.float |= o.float;
    }

    /// The level the counts support, before any intervention.
    #[must_use]
    pub fn level(&self) -> Certification3 {
        let tol = if self.float {
            TOLERANCE_F32
        } else {
            TOLERANCE_CODES
        };
        if self.total > 0 && self.equal == self.total {
            Certification3::Supports
        } else if self.total > 0 && self.max_abs <= tol {
            Certification3::Related
        } else if self.equal > 0 {
            Certification3::Associated
        } else {
            Certification3::Open
        }
    }
}

/// Compare two values cell by cell. Resident lanes are compared in code
/// space (`v + zp`): the reference holds int8 codes.
#[must_use]
pub fn compare(ours: &Value, want: &Value) -> Tally {
    if let Some(codes) = ours.decoded() {
        return compare(&codes, want);
    }
    let pairs: Vec<(f64, f64, bool)> = match (&ours.data, &want.data) {
        (Data::F32(a), Data::F32(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x), f64::from(*y), x.to_bits() == y.to_bits()))
            .collect(),
        (Data::I8(a), Data::I8(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x), f64::from(*y), x == y))
            .collect(),
        (Data::U8(a), Data::U8(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x), f64::from(*y), x == y))
            .collect(),
        (Data::I32(a), Data::I32(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x), f64::from(*y), x == y))
            .collect(),
        (Data::Bool(a), Data::Bool(b)) => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(u8::from(*x)), f64::from(u8::from(*y)), x == y))
            .collect(),
        // A type or element-count mismatch is a total disagreement.
        _ => {
            return Tally {
                equal: 0,
                total: want.len().max(1) as u64,
                max_abs: f64::INFINITY,
                strata: 1,
                float: false,
            }
        }
    };
    if ours.shape != want.shape || pairs.len() != want.len() {
        return Tally {
            equal: 0,
            total: want.len().max(1) as u64,
            max_abs: f64::INFINITY,
            strata: 1,
            float: false,
        };
    }
    Tally {
        equal: pairs.iter().filter(|p| p.2).count() as u64,
        total: pairs.len() as u64,
        max_abs: pairs.iter().map(|p| (p.0 - p.1).abs()).fold(0.0, f64::max),
        strata: 1,
        float: matches!(want.data, Data::F32(_)),
    }
}

fn confidence(n: u64) -> f32 {
    let w = n as f32;
    w / (w + 1.0)
}

/// One operator site's verdicts over W.
#[derive(Debug, Clone)]
pub struct SiteRegister {
    pub site: usize,
    pub op: Builtin,
    pub topology: Topology2,
    edges: [CausalEdge64; LANES],
    judged: u64,
    tallies: [Tally; LANES],
    /// What the LUT lane did here (tables built; `lut9` eligible/refused).
    pub lut: LutStats,
}

impl SiteRegister {
    #[must_use]
    pub fn new(site: usize, op: Builtin, first_output: usize) -> Self {
        let topology = if op == Builtin::While {
            Topology2::IndirectKnown
        } else {
            Topology2::Direct
        };
        let mut payload = CausalEdge64::ZERO;
        payload.set_s_idx(site as u8);
        payload.set_p_idx(op.code() as u8);
        payload.set_o_idx(first_output as u8);
        Self {
            site,
            op,
            topology,
            edges: [payload; LANES],
            judged: 0,
            tallies: [Tally::default(); LANES],
            lut: LutStats::default(),
        }
    }

    fn state(&self, c: Certification3) -> u8 {
        EpistemicState5::new(Epi5Gen::V1, self.topology, c).raw()
    }

    /// Record one stratum's comparison for `lane`. The cell counts are
    /// pooled exactly and the word's truth is re-encoded from the pooled
    /// tally: NARS revision on unquantized evidence (`f = Σequal / Σcells`,
    /// `c = w / (w + 1)`, `w = Σcells`). Revising two already-encoded words
    /// instead would lose evidence: at confidence 255 the evidence weight is
    /// infinite and `CausalEdge64::revision` yields 0. A pooled word carries
    /// the Revision mantissa.
    pub fn record(&mut self, lane: Lane, t: Tally) {
        let w = usize::from(lane.w());
        let bit = 1u64 << w;
        if self.judged & bit == 0 {
            self.tallies[w] = t;
            self.edges[w] = self.edges[w]
                .with_w_slot(lane.w())
                .with_epistemic_raw5(self.state(Certification3::Open));
            self.judged |= bit;
        } else {
            self.tallies[w].add(t);
            self.edges[w] =
                self.edges[w].with_inference_mantissa(InferenceType::Revision.to_mantissa());
        }
        let pooled = self.tallies[w];
        self.edges[w].set_frequency(pooled.equal as f32 / pooled.total.max(1) as f32);
        self.edges[w].set_confidence(confidence(pooled.total));
    }

    /// Set lane `lane`'s certification. Only bits 61..63 change.
    pub fn certify(&mut self, lane: Lane, to: Certification3) {
        let w = usize::from(lane.w());
        let e = self.edges[w].0;
        self.edges[w] = CausalEdge64((e & !SPARE_MASK) | (u64::from(to.code()) << SPARE_SHIFT));
    }

    /// The word at lane `w`, or `None` when the lane holds no verdict.
    #[must_use]
    pub fn word(&self, w: u8) -> Option<CausalEdge64> {
        let w = usize::from(w);
        (w < LANES && self.judged >> w & 1 == 1).then(|| self.edges[w])
    }

    #[must_use]
    pub fn tally(&self, lane: Lane) -> Option<Tally> {
        self.word(lane.w())
            .map(|_| self.tallies[usize::from(lane.w())])
    }

    #[must_use]
    pub fn judged(&self) -> u64 {
        self.judged
    }

    /// The certification currently written at lane `w`.
    #[must_use]
    pub fn level(&self, lane: Lane) -> Option<Certification3> {
        self.word(lane.w())
            .and_then(|e| Certification3::from_code(((e.0 & SPARE_MASK) >> SPARE_SHIFT) as u8))
    }

    /// The ABI filter: bit `w` set where lane `w` is judged and
    /// `(word & care) == pattern`. Read in place.
    #[must_use]
    pub fn filter(&self, pattern: u64, care: u64) -> u64 {
        let mut out = 0u64;
        let mut rest = self.judged;
        while rest != 0 {
            let w = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            if self.edges[w].0 & care == pattern {
                out |= 1 << w;
            }
        }
        out
    }

    /// Lanes certified at exactly `level`.
    #[must_use]
    pub fn certified(&self, level: Certification3) -> u64 {
        self.filter(u64::from(level.code()) << SPARE_SHIFT, SPARE_MASK)
    }

    /// Lanes certified `Supports` or `Causes`: bit-identical on all evidence.
    #[must_use]
    pub fn exact(&self) -> u64 {
        self.certified(Certification3::Supports) | self.certified(Certification3::Causes)
    }
}

/// The reference's tensors for one input line (main subgraph, by index).
pub struct Stratum {
    pub tensors: Vec<Option<Value>>,
}

/// Outputs of main-graph op `oi` that the reference exposes meaningfully:
/// consumed by a later operator, or a graph output. A WHILE output nothing
/// reads (a pass-through loop variable) has no defined reference value: the
/// interpreter may reuse its memory.
#[must_use]
pub fn observable_outputs(p: &Prepared, oi: usize) -> Vec<usize> {
    let g = &p.model.subgraphs[0];
    g.ops[oi]
        .outputs
        .iter()
        .map(|&t| t as usize)
        .filter(|&t| {
            g.outputs.contains(&(t as i32))
                || g.ops[oi + 1..]
                    .iter()
                    .any(|o| o.inputs.contains(&(t as i32)))
        })
        .collect()
}

/// The stratum's tensors with site `oi`'s int8 activation inputs resident:
/// what a resident lane receives when its producer is resident too. The
/// encode is the harness's, not the lane's, so it is not counted. For
/// CONV_2D and FULLY_CONNECTED only operand 0 is an activation: a dynamic
/// weight stays int8, as the resident kernels read the filter in int8.
fn resident_inputs(p: &Prepared, oi: usize, s: &Stratum) -> Vec<Option<Value>> {
    let g = &p.model.subgraphs[0];
    let mut vals = s.tensors.clone();
    let op = &g.ops[oi];
    let activations = match op.op {
        Builtin::Conv2d | Builtin::FullyConnected => &op.inputs[..op.inputs.len().min(1)],
        _ => &op.inputs[..],
    };
    for &i in activations {
        if i < 0 {
            continue;
        }
        let t = &g.tensors[i as usize];
        if p.model.constant(t).is_some() {
            continue;
        }
        if let (
            Some(Value {
                shape,
                data: Data::I8(q),
            }),
            Some(quant),
        ) = (&s.tensors[i as usize], &t.quant)
        {
            vals[i as usize] = Some(Value {
                shape: shape.clone(),
                data: Data::C9(Resident9::from_codes(q, quant.zero_point[0] as i32)),
            });
        }
    }
    vals
}

/// Every main-graph site's register, each lane compared against every stratum
/// on the reference's own inputs.
///
/// # Errors
/// A kernel error in any lane.
pub fn certify_sites(p: &Prepared, strata: &[Stratum]) -> KResult<Vec<SiteRegister>> {
    let g = &p.model.subgraphs[0];
    let mut regs = Vec::with_capacity(g.ops.len());
    for (oi, op) in g.ops.iter().enumerate() {
        let observable = observable_outputs(p, oi);
        let mut reg = SiteRegister::new(oi, op.op, op.outputs[0] as usize);
        for lane in Lane::ALL {
            for s in strata {
                let mut hook = LaneHook::new(lane);
                let outs = if lane.is_resident() {
                    p.eval_site(0, oi, &resident_inputs(p, oi, s), &mut hook)?
                } else {
                    p.eval_site(0, oi, &s.tensors, &mut hook)?
                };
                let lane_specific = !matches!(lane, Lane::Double | Lane::Single);
                if lane_specific && hook.specific == 0 {
                    continue; // the lane realizes nothing here: not judged
                }
                if lane == Lane::Lut {
                    reg.lut.tables += hook.lut.tables;
                    reg.lut.lut9_eligible += hook.lut.lut9_eligible;
                    reg.lut.lut9_refused += hook.lut.lut9_refused;
                }
                let mut t = Tally {
                    strata: 1,
                    ..Tally::default()
                };
                for (k, &ti) in op.outputs.iter().enumerate() {
                    if !observable.contains(&(ti as usize)) {
                        continue;
                    }
                    if let Some(want) = s.tensors[ti as usize].as_ref() {
                        let c = compare(&outs[k], want);
                        t.equal += c.equal;
                        t.total += c.total;
                        t.max_abs = t.max_abs.max(c.max_abs);
                        t.float |= c.float;
                    }
                }
                if t.total > 0 {
                    reg.record(lane, t);
                }
            }
            if let Some(t) = reg.tally(lane) {
                reg.certify(lane, t.level());
            }
        }
        regs.push(reg);
    }
    Ok(regs)
}

/// Per site, the lowest exact lane, or `None` when no lane is exact.
#[must_use]
pub fn plan(regs: &[SiteRegister]) -> Vec<Option<Lane>> {
    regs.iter()
        .map(|r| {
            let exact = r.exact();
            Lane::ALL.into_iter().find(|l| exact >> l.w() & 1 == 1)
        })
        .collect()
}

/// Per site, an exact resident lane when there is one (W6 before W7), else
/// the lowest exact lane: the plan that keeps activations resident wherever
/// that is certified.
#[must_use]
pub fn plan_resident(regs: &[SiteRegister]) -> Vec<Option<Lane>> {
    regs.iter()
        .map(|r| {
            let exact = r.exact();
            [Lane::ResidentDouble, Lane::ResidentSingle]
                .into_iter()
                .chain(Lane::ALL)
                .find(|l| exact >> l.w() & 1 == 1)
        })
        .collect()
}

/// Run the main graph with one lane per site, feeding each site the values
/// the previous sites produced (not the reference's).
///
/// # Errors
/// A kernel error.
pub fn run_plan(p: &Prepared, choice: &[Lane], input: Value) -> KResult<Vec<Option<Value>>> {
    run_plan_counted(p, choice, input).map(|(v, _)| v)
}

/// [`run_plan`], also returning the Codec9 encodes and decodes it took.
///
/// # Errors
/// A kernel error.
pub fn run_plan_counted(
    p: &Prepared,
    choice: &[Lane],
    input: Value,
) -> KResult<(Vec<Option<Value>>, Transitions)> {
    let g = &p.model.subgraphs[0];
    let mut vals: Vec<Option<Value>> = vec![None; g.tensors.len()];
    vals[g.inputs[0] as usize] = Some(input);
    let mut total = Transitions::default();
    for (oi, op) in g.ops.iter().enumerate() {
        let mut hook = LaneHook::new(choice[oi]);
        let outs = p.eval_site(0, oi, &vals, &mut hook)?;
        total.encodes += hook.transitions.encodes;
        total.decodes += hook.transitions.decodes;
        for (&ti, v) in op.outputs.iter().zip(outs) {
            vals[ti as usize] = Some(v);
        }
    }
    Ok((vals, total))
}

/// The end-to-end output tensor of the main graph.
#[must_use]
pub fn graph_output(p: &Prepared) -> usize {
    p.model.subgraphs[0].outputs[0] as usize
}

/// Promote `Supports` to `Causes` where an intervention on the site (its
/// lane swapped for a judged lane that is not exact there) changes the
/// end-to-end output on some stratum. Returns the sites promoted.
///
/// # Errors
/// A kernel error.
pub fn intervene(
    p: &Prepared,
    regs: &mut [SiteRegister],
    choice: &[Lane],
    strata: &[Stratum],
) -> KResult<Vec<usize>> {
    let out = graph_output(p);
    let input = p.model.subgraphs[0].inputs[0] as usize;
    let mut promoted = Vec::new();
    for s in 0..regs.len() {
        let chosen = choice[s];
        let exact = regs[s].exact();
        let Some(alt) = Lane::ALL
            .into_iter()
            .find(|l| regs[s].judged() >> l.w() & 1 == 1 && exact >> l.w() & 1 == 0)
        else {
            continue; // every judged lane is exact here: nothing to intervene with
        };
        let mut swapped = choice.to_vec();
        swapped[s] = alt;
        let mut flips = false;
        for st in strata {
            let x = st.tensors[input].clone().expect("input");
            let vals = run_plan(p, &swapped, x)?;
            let got = vals[out].as_ref().expect("output");
            let want = st.tensors[out].as_ref().expect("reference output");
            if compare(got, want).equal != want.len() as u64 {
                flips = true;
                break;
            }
        }
        if flips {
            regs[s].certify(chosen, Certification3::Causes);
            promoted.push(s);
        }
    }
    Ok(promoted)
}

/// Whether `dtype` carries codes (for reporting).
#[must_use]
pub fn is_code(d: DType) -> bool {
    matches!(d, DType::I8 | DType::U8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tally(equal: u64, total: u64, max_abs: f64, float: bool) -> Tally {
        Tally {
            equal,
            total,
            max_abs,
            strata: 1,
            float,
        }
    }

    #[test]
    fn levels_follow_the_counts() {
        assert_eq!(tally(10, 10, 0.0, false).level(), Certification3::Supports);
        assert_eq!(tally(9, 10, 1.0, false).level(), Certification3::Related);
        assert_eq!(tally(9, 10, 2.0, false).level(), Certification3::Associated);
        assert_eq!(tally(0, 10, 2.0, false).level(), Certification3::Open);
        assert_eq!(
            tally(9, 10, 1e-3, true).level(),
            Certification3::Associated,
            "float tolerance is 1e-4"
        );
    }

    #[test]
    fn register_words_carry_lane_truth_and_state_and_filter_selects() {
        let mut r = SiteRegister::new(26, Builtin::FullyConnected, 69);
        r.record(Lane::Double, tally(50752, 50944, 1.0, false));
        r.certify(Lane::Double, Certification3::Related);
        r.record(Lane::Single, tally(50944, 50944, 0.0, false));
        r.certify(Lane::Single, Certification3::Supports);
        let w2 = r.word(Lane::Single.w()).unwrap();
        assert_eq!(w2.w_slot(), 2);
        assert_eq!(w2.s_idx(), 26);
        assert_eq!(w2.p_idx(), 9);
        assert_eq!(w2.frequency_u8(), 255);
        let w1 = r.word(Lane::Double.w()).unwrap();
        assert!(w1.frequency_u8() < 255, "192 of 50944 cells differ");
        assert_eq!(r.exact(), 1 << 2, "only W2 is exact");
        assert_eq!(r.certified(Certification3::Related), 1 << 1);
        assert_eq!(r.word(Lane::Lut.w()), None, "an unjudged lane is absent");
        assert_eq!(plan(&[r])[0], Some(Lane::Single));
    }

    #[test]
    fn a_second_stratum_is_pooled_by_revision() {
        let mut r = SiteRegister::new(3, Builtin::Conv2d, 30);
        r.record(Lane::Double, tally(100, 100, 0.0, false));
        r.record(Lane::Double, tally(0, 100, 5.0, false));
        let w = r.word(1).unwrap();
        assert_eq!(
            w.inference_mantissa(),
            InferenceType::Revision.to_mantissa()
        );
        let f = w.frequency();
        assert!((f - 0.5).abs() < 0.01, "pooled frequency {f}");
        assert_eq!(r.tally(Lane::Double).unwrap().total, 200);
    }

    #[test]
    fn saturated_strata_keep_their_evidence() {
        // Each stratum alone encodes confidence 255; pooling must not lose it.
        let mut r = SiteRegister::new(3, Builtin::Conv2d, 30);
        let t = tally(1000, 1000, 0.0, false);
        r.record(Lane::Double, t);
        r.record(Lane::Double, t);
        let w = r.word(1).unwrap();
        assert_eq!((w.frequency_u8(), w.confidence_u8()), (255, 255));
        // Order and parity do not matter: a disagreeing stratum lowers f the same way either side.
        let mut a = SiteRegister::new(3, Builtin::Conv2d, 30);
        a.record(Lane::Double, tally(1000, 1000, 0.0, false));
        a.record(Lane::Double, tally(0, 1000, 3.0, false));
        let mut b = SiteRegister::new(3, Builtin::Conv2d, 30);
        b.record(Lane::Double, tally(0, 1000, 3.0, false));
        b.record(Lane::Double, tally(1000, 1000, 0.0, false));
        assert_eq!(
            a.word(1).unwrap().frequency_u8(),
            b.word(1).unwrap().frequency_u8()
        );
        assert_eq!(a.word(1).unwrap().frequency_u8(), 128);
    }
}
