//! Cost of the int8 operators on the EasyOCR recognizer's own tensors, per
//! site: the scalar reference kernel, the Codec9 encode of the input, and the
//! resident kernel on an already-resident input. Times are the best of
//! `BENCH_REPEATS` runs, in ns per output element; bytes are what each
//! representation holds for the site's input.
//!
//! Implementations compared against each other (scalar and resident kernel
//! per site; the three plans end to end) are interleaved: every repeat runs
//! all of them, starting at a rotating position, so none always runs first.
//! Each sample's order and raw time go to stderr before the minima are taken:
//! `raw <label> <repeat> <position> <implementation> <ns>`, tab-separated.
//!
//!   cargo run --release --example bench_resident [stratum]
//!
//! Needs `fixtures/easyocr` (tools/oracle.py). The site list is read from the
//! model, not hard-coded.

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use lance_graph_tflite::certify::{compare, graph_output, run_plan_counted};
use lance_graph_tflite::exec::Prepared;
use lance_graph_tflite::fixtures::{load_stratum, strata_dirs};
use lance_graph_tflite::kernels::{self, Config, Operand, Rounding};
use lance_graph_tflite::lanes::Lane;
use lance_graph_tflite::model::{decode, Builtin};
use lance_graph_tflite::resident::{self, Resident9, Transitions};
use lance_graph_tflite::value::{Data, Value};

/// Timed repeats after one warm-up run (`BENCH_REPEATS`, default 5).
fn repeats() -> usize {
    std::env::var("BENCH_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5)
}

fn best<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let mut out = f();
    let mut t = f64::INFINITY;
    for _ in 0..repeats().max(1) {
        let s = Instant::now();
        out = black_box(f());
        t = t.min(s.elapsed().as_nanos() as f64);
    }
    (t, out)
}

/// Times implementations of one computation interleaved: repeat `r` runs
/// implementation `(r + pos) % k` at position `pos`, so the starting one
/// rotates. Every sample is written to stderr before the minimum is taken.
/// Returns, per implementation, the best time and the last output.
fn interleaved<T>(label: &str, fs: &mut [&mut dyn FnMut() -> T]) -> Vec<(f64, T)> {
    let k = fs.len();
    let mut outs: Vec<T> = fs.iter_mut().map(|f| f()).collect();
    let mut t = vec![f64::INFINITY; k];
    for rep in 0..repeats().max(1) {
        for pos in 0..k {
            let i = (rep + pos) % k;
            let s = Instant::now();
            outs[i] = black_box(fs[i]());
            let ns = s.elapsed().as_nanos() as f64;
            eprintln!("raw\t{label}\t{rep}\t{pos}\t{i}\t{ns}");
            t[i] = t[i].min(ns);
        }
    }
    t.into_iter().zip(outs).collect()
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/easyocr");
    let bytes = std::fs::read(root.join("recognizer.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(
        &model,
        Config {
            rounding: Rounding::Double,
        },
    )
    .expect("prepare");
    let g = &model.subgraphs[0];
    let want = std::env::args().nth(1).unwrap_or_else(|| "line1".into());
    let dir = strata_dirs(&root)
        .into_iter()
        .find(|d| d.file_name().is_some_and(|n| n.to_string_lossy() == want))
        .expect("stratum");
    let s = load_stratum(&dir, g.tensors.len()).1;
    let value = |ti: usize| -> Value {
        s.tensors[ti]
            .clone()
            .or_else(|| {
                model
                    .constant(&g.tensors[ti])
                    .map(|b| Value::from_constant(&g.tensors[ti], b).expect("constant"))
            })
            .expect("tensor value")
    };
    println!(
        "stratum {want}; ns per output element, best of {}; bytes held by the site's input",
        repeats().max(1)
    );
    println!(
        "site op              outputs  scalar  encode  resident  encode+resident  int8 B   codec9 B"
    );
    let (mut sum_scalar, mut sum_enc, mut sum_res) = (0.0, 0.0, 0.0);
    for (oi, op) in g.ops.iter().enumerate() {
        if !matches!(
            op.op,
            Builtin::Conv2d | Builtin::FullyConnected | Builtin::MaxPool2d | Builtin::AveragePool2d
        ) {
            continue;
        }
        let r = if op.op == Builtin::FullyConnected {
            Rounding::Single
        } else {
            Rounding::Double
        };
        let ins: Vec<Option<Value>> = op
            .inputs
            .iter()
            .map(|&i| (i >= 0).then(|| value(i as usize)))
            .collect();
        let tensors: Vec<_> = op
            .inputs
            .iter()
            .map(|&i| (i >= 0).then(|| &g.tensors[i as usize]))
            .collect();
        let x = ins[0].as_ref().unwrap();
        let xt = tensors[0].unwrap();
        let zp = xt.quant.as_ref().unwrap().zero_point[0] as i32;
        let out_t = &g.tensors[op.outputs[0] as usize];
        fn operand<'a>(
            t: &[Option<&'a lance_graph_tflite::model::Tensor>],
            k: usize,
            v: &'a Value,
        ) -> Operand<'a> {
            Operand {
                value: v,
                tensor: t[k].unwrap(),
            }
        }
        let operand = |k: usize, v| operand(&tensors, k, v);
        let (t_enc, enc) = best(|| Resident9::from_codes(x.i8().unwrap(), zp));
        let xr = Value {
            shape: x.shape.clone(),
            data: Data::C9(enc),
        };
        let (t_scalar, want_v, t_res, got_v) = match op.op {
            Builtin::Conv2d | Builtin::FullyConnected => {
                let f = operand(1, ins[1].as_ref().unwrap());
                let b = ins.get(2).and_then(Option::as_ref).map(|v| operand(2, v));
                let conv = op.op == Builtin::Conv2d;
                let mut scalar = || {
                    if conv {
                        kernels::conv2d_i8(&operand(0, x), &f, b.as_ref(), out_t, &op.options, r)
                    } else {
                        kernels::fc_i8(&operand(0, x), &f, b.as_ref(), out_t, &op.options, r)
                    }
                    .unwrap()
                };
                let mut res = || {
                    let mut t = Transitions::default();
                    if conv {
                        resident::conv2d(
                            &operand(0, &xr),
                            &f,
                            b.as_ref(),
                            out_t,
                            &op.options,
                            r,
                            &mut t,
                        )
                    } else {
                        resident::fully_connected(
                            &operand(0, &xr),
                            &f,
                            b.as_ref(),
                            out_t,
                            &op.options,
                            r,
                            &mut t,
                        )
                    }
                    .unwrap()
                };
                let mut v = interleaved(&format!("site{oi}"), &mut [&mut scalar, &mut res]);
                let (tr, gv) = v.pop().unwrap();
                let (ts, w) = v.pop().unwrap();
                (ts, w, tr, gv)
            }
            _ => {
                let max = op.op == Builtin::MaxPool2d;
                let mut scalar =
                    || kernels::pool_i8(&operand(0, x), out_t, &op.options, max).unwrap();
                let mut res = || {
                    let mut t = Transitions::default();
                    resident::pool(&operand(0, &xr), out_t, &op.options, max, &mut t).unwrap()
                };
                let mut v = interleaved(&format!("site{oi}"), &mut [&mut scalar, &mut res]);
                let (tr, gv) = v.pop().unwrap();
                let (ts, w) = v.pop().unwrap();
                (ts, w, tr, gv)
            }
        };
        assert_eq!(
            got_v.decoded().unwrap().data,
            want_v.data,
            "site {oi}: results differ"
        );
        let n = want_v.len() as f64;
        let Data::C9(res) = &xr.data else {
            unreachable!()
        };
        println!(
            "{oi:>4} {:<15} {:>8} {:>7.2} {:>7.2} {:>9.2} {:>16.2} {:>8} {:>9}",
            format!("{:?}", op.op),
            want_v.len(),
            t_scalar / n,
            t_enc / n,
            t_res / n,
            (t_enc + t_res) / n,
            x.len(),
            res.bytes(),
        );
        sum_scalar += t_scalar;
        sum_enc += t_enc;
        sum_res += t_res;
    }
    println!(
        "sum over these sites, µs: scalar {:.1}, encode {:.1}, resident {:.1}",
        sum_scalar / 1e3,
        sum_enc / 1e3,
        sum_res / 1e3
    );

    // End to end: the certified reference plan (W1, W2 at FC) against the
    // certified resident plan (W6, W7 at FC), on the same input.
    let resident_ops = |b: Builtin| {
        matches!(
            b,
            Builtin::Conv2d
                | Builtin::MaxPool2d
                | Builtin::AveragePool2d
                | Builtin::Transpose
                | Builtin::Reshape
                | Builtin::Dequantize
        )
    };
    let reference: Vec<Lane> = g
        .ops
        .iter()
        .map(|o| {
            if o.op == Builtin::FullyConnected {
                Lane::Single
            } else {
                Lane::Double
            }
        })
        .collect();
    let resident_plan: Vec<Lane> = g
        .ops
        .iter()
        .enumerate()
        .map(|(oi, o)| match o.op {
            Builtin::FullyConnected => Lane::ResidentSingle,
            Builtin::Quantize if oi > 0 => Lane::ResidentDouble,
            b if resident_ops(b) => Lane::ResidentDouble,
            _ => Lane::Double,
        })
        .collect();
    // Per-operator encode, as #2319 did: only CONV_2D and FC on the Codec9
    // dot; every other operator reads int8 codes, so each conv output is
    // decoded again by its consumer (#2319 itself wrote int8 directly, so
    // this is an upper bound on its transitions).
    let per_op: Vec<Lane> = g
        .ops
        .iter()
        .map(|o| match o.op {
            Builtin::FullyConnected => Lane::ResidentSingle,
            Builtin::Conv2d => Lane::ResidentDouble,
            _ => Lane::Double,
        })
        .collect();
    let input = s.tensors[g.inputs[0] as usize].clone().unwrap();
    let out = graph_output(&p);
    // Implementations 0, 1, 2 in the raw samples: reference, resident, per-operator.
    let mut run_ref = || run_plan_counted(&p, &reference, input.clone()).unwrap();
    let mut run_res = || run_plan_counted(&p, &resident_plan, input.clone()).unwrap();
    let mut run_per = || run_plan_counted(&p, &per_op, input.clone()).unwrap();
    let mut v = interleaved("e2e", &mut [&mut run_ref, &mut run_res, &mut run_per]);
    let (t_per, (per_vals, tp)) = v.pop().unwrap();
    let (t_res, (res_vals, tr)) = v.pop().unwrap();
    let (t_ref, ref_vals) = v.pop().unwrap();
    // The gate is the reference plan on this machine: every plan must equal
    // it exactly. Agreement with the oracle (dumped on x86 by LiteRT) is
    // reported, not asserted: the f32 BiLSTM calls the platform's expf/tanhf.
    let base = ref_vals.0[out].as_ref().unwrap();
    for (name, v) in [("per-operator", &per_vals), ("resident", &res_vals)] {
        let c = compare(v[out].as_ref().unwrap(), base);
        assert_eq!(
            c.equal, c.total,
            "{name} plan differs from the reference plan"
        );
    }
    let want = s.tensors[out].as_ref().unwrap();
    let oracle = compare(base, want);
    println!(
        "reference plan vs the x86 oracle: {}/{} output cells equal",
        oracle.equal, oracle.total
    );
    println!(
        "end to end, µs: reference plan {:.0} ({:?}), per-operator encode {:.0} ({:?}), resident plan {:.0} ({:?})",
        t_ref / 1e3,
        ref_vals.1,
        t_per / 1e3,
        tp,
        t_res / 1e3,
        tr
    );
}
