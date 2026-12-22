//! The closed int8 Blendshape V2 export (`face_blendshapes_int8_closed.tflite`,
//! SHA-256 `f296d92d…7ffebcd2`; every op int8 in and out) against LiteRT
//! v2.3.0: the int8 MEAN, SUM, SQUARED_DIFFERENCE, DIV, SQRT, RSQRT and
//! LOGISTIC of `kernels_i8` (EXO-631). Two oracles: `BUILTIN_REF` for every
//! site but the SUM, whose reference wrapper reads int8 as `uint8_t`, and
//! LiteRT's optimized kernels (`opt/`) for the SUM.
//!
//! Needs `fixtures/blendshape_int8/` written by `tools/blendshape_int8_oracle.py`
//! (the model, the 67-row corpus quantized to int8 with its LiteRT outputs, and
//! four strata of every main-graph tensor), so the tests are `#[ignore]`d:
//!
//! ```text
//! python3 -I tools/blendshape_int8_oracle.py <face_blendshapes_int8_closed.tflite> \
//!     <myth>/tests/fixtures/blendshape-v2-oracle fixtures/blendshape_int8
//! cargo test --release --test blendshape_int8 -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lance_graph_onnx::compare::{compare9, identity_table};
use lance_graph_tflite::certify::{certify_sites, plan};
use lance_graph_tflite::exec::{Prepared, Reference};
use lance_graph_tflite::fixtures::{load_stratum, strata_dirs};
use lance_graph_tflite::kernels::{q1, Config, Rounding};
use lance_graph_tflite::landmarks::{FixedRadius, Landmarks};
use lance_graph_tflite::lanes::{Lane, LaneHook};
use lance_graph_tflite::model::{decode, Builtin};
use lance_graph_tflite::value::{Data, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/blendshape_int8")
}

fn i8s(p: &Path) -> Vec<i8> {
    std::fs::read(p)
        .expect("corpus file")
        .into_iter()
        .map(|b| b as i8)
        .collect()
}

const CFG: Config = Config::parity(Rounding::Double);

/// Per builtin `(sites, exact)` and the inexact `(site, builtin)` list, each
/// site run on the oracle's own inputs and compared bit for bit.
type SiteTable = (BTreeMap<String, (usize, usize)>, Vec<(usize, Builtin)>);

fn site_table(dir: &Path) -> SiteTable {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("the int8 graph is admitted");
    let g = &model.subgraphs[0];
    assert_eq!(g.ops.len(), 133);
    let p = Prepared::new(&model, CFG).expect("prepare");
    let dirs = strata_dirs(dir);
    assert_eq!(
        dirs.len(),
        4,
        "strata s00, s41, s65, s66 in {}",
        dir.display()
    );
    let strata: Vec<_> = dirs
        .iter()
        .map(|d| load_stratum(d, g.tensors.len()).1)
        .collect();
    let regs = certify_sites(&p, &strata).expect("certify");
    let choice = plan(&regs);
    let mut per_op: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (r, c) in regs.iter().zip(&choice) {
        let e = per_op.entry(format!("{:?}", r.op)).or_default();
        e.0 += 1;
        if c.is_some() {
            e.1 += 1;
        }
    }
    println!("{}:", dir.display());
    for (op, (sites, exact)) in &per_op {
        println!("  {op:<18} {exact:>3}/{sites:<3} sites exact");
    }
    let missing = regs
        .iter()
        .zip(&choice)
        .filter(|(_, c)| c.is_none())
        .map(|(r, _)| (r.site, r.op))
        .collect();
    (per_op, missing)
}

#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn every_operator_site_is_exact_against_litert() {
    let (per_op, missing_ref) = site_table(&root());
    let (_, missing_opt) = site_table(&root().join("opt"));
    println!("inexact against BUILTIN_REF: {missing_ref:?}");
    println!("inexact against the optimized kernels: {missing_opt:?}");
    // Against the reference kernels only the SUM differs: BUILTIN_REF reads its
    // int8 data as uint8_t, and our SUM is LiteRT's optimized (signed) SUM.
    assert_eq!(missing_ref, vec![(3, Builtin::Sum)]);
    // That SUM is exact against the optimized kernels. The optimized CONV_2D
    // rounds differently from the reference one; nothing else differs.
    assert!(missing_opt.iter().all(|(_, b)| *b == Builtin::Conv2d));
    // So every site is bit-exact against one of LiteRT's two kernel sets.
    assert!(missing_ref.iter().all(|m| !missing_opt.contains(m)));
    // Every one of the seven new int8 kernels is exercised by the graph.
    for b in [
        Builtin::Mean,
        Builtin::Sum,
        Builtin::SquaredDifference,
        Builtin::Div,
        Builtin::Sqrt,
        Builtin::Rsqrt,
        Builtin::Logistic,
    ] {
        assert!(per_op.contains_key(&format!("{b:?}")), "{b:?} has a site");
    }
}

/// The whole graph on each stratum's input: every tensor before the SUM equals
/// BUILTIN_REF; the SUM output equals the optimized kernels' SUM; and the
/// corrected SUM changes tensors downstream (the defect is load-bearing).
#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn the_whole_graph_matches_litert_through_the_sum() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let g = &model.subgraphs[0];
    let p = Prepared::new(&model, CFG).expect("prepare");
    let sum_site = g
        .ops
        .iter()
        .position(|o| o.op == Builtin::Sum)
        .expect("one SUM");
    assert_eq!(sum_site, 3);
    let produced_after: Vec<usize> = g.ops[sum_site + 1..]
        .iter()
        .flat_map(|o| o.outputs.iter().map(|&t| t as usize))
        .collect();
    let sum_out = g.ops[sum_site].outputs[0] as usize;
    for dir in strata_dirs(&root()) {
        let (_, r) = load_stratum(&dir, g.tensors.len());
        let opt_dir = root()
            .join("opt")
            .join(dir.file_name().expect("stratum name"));
        let (_, o) = load_stratum(&opt_dir, g.tensors.len());
        let input = r.tensors[g.inputs[0] as usize].clone().expect("input");
        let (_, vals) = p.run(vec![input], &mut Reference).expect("run");
        let (mut before, mut changed_after) = (0, 0);
        for (i, want) in r.tensors.iter().enumerate() {
            let (Some(want), Some(ours)) = (want, &vals[i]) else {
                continue;
            };
            if i == sum_out {
                assert_eq!(
                    Some(ours),
                    o.tensors[i].as_ref(),
                    "{}: SUM output",
                    dir.display()
                );
                assert_ne!(ours, want, "{}: the REF SUM differs", dir.display());
            } else if produced_after.contains(&i) {
                changed_after += usize::from(ours != want);
            } else {
                assert_eq!(
                    ours,
                    want,
                    "{}: tensor {i} ({})",
                    dir.display(),
                    g.tensors[i].name
                );
                before += 1;
            }
        }
        println!(
            "{}: {before} tensors equal BUILTIN_REF before the SUM; SUM equals the optimized kernel; \
             {changed_after}/{} downstream tensors change",
            dir.display(),
            produced_after.len()
        );
        assert!(changed_after > 0);
    }
}

/// The 67-row corpus: the resident Codec9 lane equals the reference lane code
/// for code; with the signed SUM the outputs differ from BUILTIN_REF's.
#[test]
#[ignore = "needs fixtures/blendshape_int8 (tools/blendshape_int8_oracle.py)"]
fn the_67_input_corpus_resident_lane_equals_the_reference_lane() {
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(&model, CFG).expect("prepare");
    let x = i8s(&root().join("inputs_67x146x2.i8"));
    let litert_ref = i8s(&root().join("litert_67x52.i8"));
    assert_eq!((x.len(), litert_ref.len()), (67 * 292, 67 * 52));
    let (mut same_lanes, mut equal_ref) = (0, 0);
    for i in 0..67 {
        let v = Value {
            shape: vec![1, 146, 2],
            data: Data::I8(x[i * 292..(i + 1) * 292].to_vec()),
        };
        let (outs, _) = p
            .run(vec![v.clone()], &mut Reference)
            .expect("reference run");
        let y_ref = outs[0].i8().expect("i8").to_vec();
        let mut hook = LaneHook::new(Lane::ResidentDouble);
        let (outs, _) = p.run(vec![v], &mut hook).expect("resident run");
        // The last op (LOGISTIC) has no resident realization: its output is
        // plain int8 codes; a resident output would be a Codec9 lane.
        let y = outs[0].decoded().unwrap_or_else(|| outs[0].clone());
        same_lanes += y
            .i8()
            .expect("i8")
            .iter()
            .zip(&y_ref)
            .filter(|(a, b)| a == b)
            .count();
        equal_ref += y_ref
            .iter()
            .zip(&litert_ref[i * 52..(i + 1) * 52])
            .filter(|(a, b)| a == b)
            .count();
    }
    println!(
        "resident lane equals reference lane on {same_lanes}/3484 codes; \
         {equal_ref}/3484 equal BUILTIN_REF (whose SUM reads int8 as uint8_t)"
    );
    assert_eq!(same_lanes, 67 * 52);
    assert!(equal_ref < 67 * 52);
}

fn f32s(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .expect("corpus file")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Face size against accuracy, on the corpus's 34 rows outside the export's
/// calibration set (0..33). The oracle is LiteRT's float output, which ignores
/// face size. Streamed at the calibration radius the scores hold at every size;
/// quantized as they are, large faces collapse, so the size loss is real here.
#[test]
#[ignore = "needs fixtures/blendshape_int8 and fixtures/blendshape_v2"]
fn streamed_landmarks_hold_their_accuracy_at_every_face_size() {
    // The export was calibrated at radius 73.97..75.07 px on a 0..502 px input.
    const AT: FixedRadius = FixedRadius {
        radius: 74.5,
        centroid: [250.0; 2],
    };
    let bytes = std::fs::read(root().join("model.tflite")).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(&model, CFG).expect("prepare");
    let g = &model.subgraphs[0];
    let qin = q1(&g.tensors[g.inputs[0] as usize]).expect("input grid");
    let qout = q1(&g.tensors[g.outputs[0] as usize]).expect("output grid");
    let v2 = root().with_file_name("blendshape_v2");
    let x = f32s(&v2.join("inputs_67x146x2.f32"));
    let want = f32s(&v2.join("litert_67x52.f32"));
    let table = identity_table();
    let score = |v: Value, i: usize| {
        let outs = p.infer(vec![v], &mut Reference).expect("run");
        let y: Vec<f64> = outs[0]
            .i8()
            .expect("i8")
            .iter()
            .map(|&c| f64::from(qout.0) * f64::from(i32::from(c) - qout.1))
            .collect();
        let w: Vec<f64> = want[i * 52..(i + 1) * 52]
            .iter()
            .map(|&s| s.into())
            .collect();
        compare9(&y, &w, &table).pearson
    };
    let mut direct_at = Vec::new();
    for radius in [30.0, 75.0, 120.0] {
        let (mut streamed, mut direct) = (0.0, 0.0);
        for i in 33..67 {
            // The test makes the differently sized face; the API never copies one.
            let row = &x[i * 292..(i + 1) * 292];
            let f = Landmarks::packed(row).expect("row").frame().expect("face");
            let sized: Vec<f32> = row
                .iter()
                .enumerate()
                .map(|(k, &v)| {
                    ((f64::from(v) - f.centroid[k & 1]) * radius / f.radius + 250.0) as f32
                })
                .collect();
            let (v, placed) = p
                .landmark_input(Landmarks::packed(&sized).expect("row"), AT)
                .expect("input");
            assert_eq!(placed.saturated, 0);
            assert!((placed.frame.radius - radius).abs() < 1e-3);
            streamed += score(v, i) / 34.0;
            let codes = sized
                .iter()
                .map(|&v| ((v / qin.0).round() + qin.1 as f32).clamp(-128.0, 127.0) as i8)
                .collect();
            let v = Value {
                shape: vec![1, 146, 2],
                data: Data::I8(codes),
            };
            direct += score(v, i) / 34.0;
        }
        println!("radius {radius:>5}: mean Pearson streamed {streamed:.4}, as is {direct:.4}");
        assert!(streamed > 0.99, "radius {radius}: {streamed}");
        direct_at.push(direct);
    }
    assert!(
        direct_at[2] < 0.9,
        "unnormalised large faces: {direct_at:?}"
    );
}
