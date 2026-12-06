//! Resident Codec9 kernels against the reference int8 kernels, operator by
//! operator, on synthetic tensors chosen to hit the cases the EasyOCR
//! fixtures may not: padding taps in every window corner, all-negative
//! windows next to a `+0`, nonzero zero points, saturation, ReLU and both
//! requantization roundings. No fixtures needed.

use lance_graph_tflite::exec::Hook;
use lance_graph_tflite::kernels::{self, Operand, Rounding};
use lance_graph_tflite::lanes::{Lane, LaneHook};
use lance_graph_tflite::model::{Act, Builtin, DType, Op, Options, Padding, Quant, Tensor};
use lance_graph_tflite::resident::{self, Resident9, Transitions};
use lance_graph_tflite::value::{Data, Value};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn i8s(&mut self, n: usize) -> Vec<i8> {
        (0..n).map(|_| self.next() as i8).collect()
    }
}

fn tensor(dtype: DType, shape: &[usize], scale: Vec<f32>, zp: Vec<i64>) -> Tensor {
    Tensor {
        name: "t".into(),
        dtype,
        shape: shape.iter().map(|&d| d as i32).collect(),
        buffer: 0,
        quant: Some(Quant {
            scale,
            zero_point: zp,
            dim: 0,
        }),
    }
}

fn i8v(shape: &[usize], q: Vec<i8>) -> Value {
    Value {
        shape: shape.to_vec(),
        data: Data::I8(q),
    }
}

fn resident_of(v: &Value, zp: i32) -> Value {
    Value {
        shape: v.shape.clone(),
        data: Data::C9(Resident9::from_codes(v.i8().unwrap(), zp)),
    }
}

/// The resident result, decoded, must equal the reference result exactly.
fn same(ours: &Value, want: &Value, what: &str) {
    let codes = ours.decoded().expect("a resident output");
    assert_eq!(codes.shape, want.shape, "{what}: shape");
    assert_eq!(codes.data, want.data, "{what}");
}

/// Requantization: CONV_2D, SAME and VALID, ReLU or none, both roundings,
/// nonzero zero points, a large multiplier so codes saturate.
#[test]
fn conv_requantizes_into_resident_lanes_exactly() {
    let mut rng = Rng(0xC0FFEE);
    let mut saturated = 0;
    for (padding, act, r, zi, zo, so) in [
        (Padding::Same, Act::None, Rounding::Double, -128, -128, 0.02),
        (Padding::Same, Act::Relu, Rounding::Single, -102, 3, 0.05),
        (Padding::Valid, Act::None, Rounding::Single, 1, -1, 0.001),
        (Padding::Valid, Act::Relu, Rounding::Double, 0, 127, 0.3),
    ] {
        let (h, w, ci, co) = (5, 7, 70, 3);
        let xs = [1, h, w, ci];
        let xt = tensor(DType::I8, &xs, vec![0.03], vec![zi]);
        let xv = i8v(&xs, rng.i8s(h * w * ci));
        let fs = [co, 3, 3, ci];
        let ft = tensor(DType::I8, &fs, vec![0.01, 0.02, 0.005], vec![0, 0, 0]);
        let fv = i8v(&fs, rng.i8s(co * 9 * ci));
        let bt = tensor(DType::I32, &[co], vec![1.0], vec![0]);
        let bv = Value {
            shape: vec![co],
            data: Data::I32(vec![1000, -5000, 7]),
        };
        let ot = tensor(DType::I8, &[1], vec![so], vec![i64::from(zo)]);
        let opt = Options::Conv2d {
            padding,
            stride: (1, 2),
            act,
        };
        let f = Operand {
            value: &fv,
            tensor: &ft,
        };
        let b = Operand {
            value: &bv,
            tensor: &bt,
        };
        let want = kernels::conv2d_i8(
            &Operand {
                value: &xv,
                tensor: &xt,
            },
            &f,
            Some(&b),
            &ot,
            &opt,
            r,
        )
        .unwrap();
        let xr = resident_of(&xv, zi as i32);
        let mut t = Transitions::default();
        let got = resident::conv2d(
            &Operand {
                value: &xr,
                tensor: &xt,
            },
            &f,
            Some(&b),
            &ot,
            &opt,
            r,
            &mut t,
        )
        .unwrap();
        same(&got, &want, &format!("conv {padding:?} {act:?} {r:?}"));
        assert_eq!(
            t.total(),
            0,
            "a resident input is read without a transition"
        );
        let codes = want.i8().unwrap();
        saturated += codes.iter().filter(|&&c| c == -128 || c == 127).count();
    }
    assert!(
        saturated > 0,
        "no code saturated: the clamp is not exercised"
    );
}

/// FULLY_CONNECTED, both roundings, with and without bias.
#[test]
fn fully_connected_requantizes_into_resident_lanes_exactly() {
    let mut rng = Rng(0xFACE);
    for (r, zi, zo) in [(Rounding::Single, -102, -1), (Rounding::Double, -1, -14)] {
        let (batches, k, units) = (5, 200, 9);
        let xs = [batches, k];
        let xt = tensor(DType::I8, &xs, vec![0.04], vec![zi]);
        let xv = i8v(&xs, rng.i8s(batches * k));
        let fs = [units, k];
        let ft = tensor(DType::I8, &fs, vec![0.003; units], vec![0; units]);
        let fv = i8v(&fs, rng.i8s(units * k));
        let ot = tensor(DType::I8, &[1], vec![0.02], vec![zo]);
        let opt = Options::FullyConnected {
            act: Act::None,
            keep_num_dims: false,
        };
        let f = Operand {
            value: &fv,
            tensor: &ft,
        };
        let want = kernels::fc_i8(
            &Operand {
                value: &xv,
                tensor: &xt,
            },
            &f,
            None,
            &ot,
            &opt,
            r,
        )
        .unwrap();
        let xr = resident_of(&xv, zi as i32);
        let mut t = Transitions::default();
        let got = resident::fully_connected(
            &Operand {
                value: &xr,
                tensor: &xt,
            },
            &f,
            None,
            &ot,
            &opt,
            r,
            &mut t,
        )
        .unwrap();
        same(&got, &want, &format!("fc {r:?}"));
    }
}

/// The resident CONV_2D / FULLY_CONNECTED kernels read the filter as int8.
/// A resident (dynamic) weight must not reach them: the lane decodes both
/// operands and runs the reference kernel, so the result still equals it.
#[test]
fn a_resident_weight_falls_back_to_the_reference_kernel() {
    let mut rng = Rng(0xBEEF);
    let (batches, k, units, zi) = (3, 64, 5, -7);
    let xs = [batches, k];
    let xt = tensor(DType::I8, &xs, vec![0.04], vec![zi]);
    let xv = i8v(&xs, rng.i8s(batches * k));
    let fs = [units, k];
    let ft = tensor(DType::I8, &fs, vec![0.003], vec![0]);
    let fv = i8v(&fs, rng.i8s(units * k));
    let ot = tensor(DType::I8, &[batches, units], vec![0.02], vec![3]);
    let opt = Options::FullyConnected {
        act: Act::None,
        keep_num_dims: false,
    };
    let want = kernels::fc_i8(
        &Operand {
            value: &xv,
            tensor: &xt,
        },
        &Operand {
            value: &fv,
            tensor: &ft,
        },
        None,
        &ot,
        &opt,
        Rounding::Single,
    )
    .unwrap();
    let op = Op {
        op: Builtin::FullyConnected,
        version: 1,
        inputs: vec![0, 1],
        outputs: vec![2],
        options: opt,
    };
    let (xr, fr) = (resident_of(&xv, zi as i32), resident_of(&fv, 0));
    let ins = [
        Some(Operand {
            value: &xr,
            tensor: &xt,
        }),
        Some(Operand {
            value: &fr,
            tensor: &ft,
        }),
    ];
    let mut hook = LaneHook::new(Lane::ResidentSingle);
    let got = hook
        .replace((0, 0), &op, &ins, &[&ot])
        .expect("the lane handles the site")
        .expect("a resident weight is decoded, not rejected");
    assert_eq!(got.len(), 1);
    let got = got[0].decoded().unwrap_or_else(|| got[0].clone());
    assert_eq!(got.data, want.data, "fc with a resident weight");
}

/// An absent weight must reach the reference kernel, which reports an error,
/// and never panic in the resident lane.
#[test]
fn an_absent_weight_is_an_error_not_a_panic() {
    let xs = [2, 8];
    let xt = tensor(DType::I8, &xs, vec![0.04], vec![0]);
    let xv = i8v(&xs, vec![1; 16]);
    let ot = tensor(DType::I8, &[2, 4], vec![0.02], vec![0]);
    for (b, opt) in [
        (
            Builtin::FullyConnected,
            Options::FullyConnected {
                act: Act::None,
                keep_num_dims: false,
            },
        ),
        (
            Builtin::Conv2d,
            Options::Conv2d {
                padding: Padding::Valid,
                stride: (1, 1),
                act: Act::None,
            },
        ),
    ] {
        let op = Op {
            op: b,
            version: 1,
            inputs: vec![0, -1],
            outputs: vec![2],
            options: opt,
        };
        for ins in [
            vec![Some(Operand {
                value: &xv,
                tensor: &xt,
            })],
            vec![
                Some(Operand {
                    value: &xv,
                    tensor: &xt,
                }),
                None,
            ],
        ] {
            let mut hook = LaneHook::new(Lane::ResidentDouble);
            let r = hook
                .replace((0, 0), &op, &ins, &[&ot])
                .expect("the lane handles the site");
            assert!(r.is_err(), "{b:?} without a weight must be an error");
        }
    }
}

/// Padding and polarity: SAME pools on all-negative data with a single `+0`
/// per window. Every window touches padding (3x3 window, stride 1), so the
/// never-touched taps must be ignored by max while the touched `+0` wins.
#[test]
fn pools_keep_plus_zero_apart_from_never_touched_padding() {
    let (h, w, c, zp) = (4, 5, 67, 7);
    let xs = [1, h, w, c];
    // All codes below the zero point (negative lanes), except one +0 per row.
    let mut q: Vec<i8> = (0..h * w * c)
        .map(|i| (zp - 1 - (i % 50) as i64) as i8)
        .collect();
    for y in 0..h {
        for ch in 0..c {
            q[(y * w + (ch % w)) * c + ch] = zp as i8;
        }
    }
    let xv = i8v(&xs, q);
    let xt = tensor(DType::I8, &xs, vec![0.1], vec![zp]);
    let ot = tensor(DType::I8, &[1], vec![0.1], vec![zp]);
    let xr = resident_of(&xv, zp as i32);
    let mut wins_plus_zero = 0;
    for max in [true, false] {
        let opt = Options::Pool2d {
            padding: Padding::Same,
            stride: (1, 1),
            filter: (3, 3),
            act: Act::None,
        };
        let want = kernels::pool_i8(
            &Operand {
                value: &xv,
                tensor: &xt,
            },
            &ot,
            &opt,
            max,
        )
        .unwrap();
        let mut t = Transitions::default();
        let got = resident::pool(
            &Operand {
                value: &xr,
                tensor: &xt,
            },
            &ot,
            &opt,
            max,
            &mut t,
        )
        .unwrap();
        same(&got, &want, &format!("pool max={max}"));
        if max {
            wins_plus_zero = want
                .i8()
                .unwrap()
                .iter()
                .filter(|&&c| i64::from(c) == zp)
                .count();
        }
    }
    assert!(
        wins_plus_zero > 0,
        "+0 never won a window: polarity not exercised"
    );
}

/// Rounding: average pooling in code space, with the operator's own
/// counterexample (zp = 1, codes [0, 1] average to 1) and random windows.
#[test]
fn average_pool_rounds_in_code_space() {
    let xs = [1, 1, 2, 1];
    let xt = tensor(DType::I8, &xs, vec![0.1], vec![1]);
    let ot = tensor(DType::I8, &[1], vec![0.1], vec![1]);
    let xv = i8v(&xs, vec![0, 1]);
    let opt = Options::Pool2d {
        padding: Padding::Valid,
        stride: (1, 2),
        filter: (1, 2),
        act: Act::None,
    };
    let want = kernels::pool_i8(
        &Operand {
            value: &xv,
            tensor: &xt,
        },
        &ot,
        &opt,
        false,
    )
    .unwrap();
    assert_eq!(
        want.i8().unwrap(),
        &[1],
        "the reference averages codes [0, 1] to 1"
    );
    let xr = resident_of(&xv, 1);
    let mut t = Transitions::default();
    let got = resident::pool(
        &Operand {
            value: &xr,
            tensor: &xt,
        },
        &ot,
        &opt,
        false,
        &mut t,
    )
    .unwrap();
    same(&got, &want, "zp 1, codes [0, 1]");

    let mut rng = Rng(0xA5A5);
    for zp in [-128i64, -102, -1, 1, 64] {
        let xs = [1, 3, 9, 70];
        let xt = tensor(DType::I8, &xs, vec![0.1], vec![zp]);
        let ot = tensor(DType::I8, &[1], vec![0.1], vec![zp]);
        let xv = i8v(&xs, rng.i8s(3 * 9 * 70));
        let opt = Options::Pool2d {
            padding: Padding::Same,
            stride: (2, 2),
            filter: (3, 2),
            act: Act::None,
        };
        let want = kernels::pool_i8(
            &Operand {
                value: &xv,
                tensor: &xt,
            },
            &ot,
            &opt,
            false,
        )
        .unwrap();
        let xr = resident_of(&xv, zp as i32);
        let got = resident::pool(
            &Operand {
                value: &xr,
                tensor: &xt,
            },
            &ot,
            &opt,
            false,
            &mut t,
        )
        .unwrap();
        same(&got, &want, &format!("avg zp {zp}"));
    }
}

/// QUANTIZE into lanes (from f32) and out of lanes (to uint8), and
/// DEQUANTIZE from lanes, against the reference.
#[test]
fn quantize_and_dequantize_cross_the_lanes_exactly() {
    let n = 1000;
    let f: Vec<f32> = (0..n)
        .map(|i| (i as f32 - 500.0) * 0.0137 + 0.5 * 0.1)
        .collect();
    let fv = Value {
        shape: vec![n],
        data: Data::F32(f),
    };
    let ft = Tensor {
        name: "f".into(),
        dtype: DType::F32,
        shape: vec![n as i32],
        buffer: 0,
        quant: None,
    };
    for zp in [-102i64, -1, 0, 3] {
        let ot = tensor(DType::I8, &[n], vec![0.05], vec![zp]);
        let want = kernels::quantize(
            &Operand {
                value: &fv,
                tensor: &ft,
            },
            &ot,
            Rounding::Double,
        )
        .unwrap();
        let got = resident::quantize(
            &Operand {
                value: &fv,
                tensor: &ft,
            },
            &ot,
            Rounding::Double,
        )
        .unwrap();
        same(&got, &want, &format!("quantize f32 -> lanes zp {zp}"));

        // Out of the lanes into uint8, both roundings.
        let ut = tensor(DType::U8, &[n], vec![0.09], vec![114]);
        for r in [Rounding::Double, Rounding::Single] {
            let want_u8 = kernels::quantize(
                &Operand {
                    value: &want,
                    tensor: &ot,
                },
                &ut,
                r,
            )
            .unwrap();
            let got_u8 = resident::quantize(
                &Operand {
                    value: &got,
                    tensor: &ot,
                },
                &ut,
                r,
            )
            .unwrap();
            assert_eq!(got_u8, want_u8, "lanes -> u8 zp {zp} {r:?}");
        }

        // DEQUANTIZE: bit-identical f32.
        let want_f = kernels::dequantize(&Operand {
            value: &want,
            tensor: &ot,
        })
        .unwrap();
        let got_f = resident::dequantize(&Operand {
            value: &got,
            tensor: &ot,
        })
        .unwrap();
        let (a, b) = (want_f.f32().unwrap(), got_f.f32().unwrap());
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "dequantize zp {zp}"
        );
    }
}
