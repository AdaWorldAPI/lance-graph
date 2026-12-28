//! Optional-output ONNX RNN/GRU/LSTM routing through the real admitted
//! caller path (`resolve` -> `Plan::run` and `run_node_by_node`), verifying
//! exact logical slot identity, key sets, and native method selection.

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use serde_json::Value as Json;
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions};
use tract_harvest_probe::registry::{registry, Refusal};
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;

fn f32_value(v: &Json) -> Value {
    let shape: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    let vals: Vec<i64> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    Value::F32(
        ArrayD::from_shape_vec(IxDyn(&shape), vals)
            .unwrap()
            .mapv(|b| f32::from_bits(b as u32)),
    )
}

fn hex_bytes(h: &str) -> Vec<u8> {
    (0..h.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn optional_recurrent_outputs_keep_slot_identity_and_keys() {
    let manifest: Json = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fixtures/ops/single.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let wanted = [
        "LSTM optional demand 111",
        "LSTM optional demand 110",
        "LSTM optional demand 101",
        "LSTM optional demand 100",
        "LSTM optional demand 011",
        "LSTM optional demand 010",
        "LSTM optional demand 001",
        "LSTM Y and Y_h without Y_c",
        "RNN optional Y only",
        "RNN optional empty Y with Y_h",
        "RNN slot 0 name is arbitrary",
        "GRU optional Y only",
        "GRU optional empty Y with Y_h",
    ];
    for name in wanted {
        let case = manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("missing manifest case {name}"));
        let bytes = hex_bytes(case["model"].as_str().unwrap());
        let src = SourceInventory::from_bytes(&bytes).unwrap();
        let node_outputs = &src.nodes[0].outputs;
        let non_empty: Vec<&str> = node_outputs
            .iter()
            .filter(|s| !s.is_empty())
            .map(String::as_str)
            .collect();
        let facts = tract_facts(&bytes, &[])
            .map_err(|e| Refusal::Frontend(format!("{e:?}")))
            .unwrap();
        let g = OnnxGraph::build(&src, &facts).unwrap();
        let reg = registry();
        let store = FrameStore::new(revisions(&src, &reg, &g));
        let p = resolve(&src, g, &reg, &store).unwrap();
        // Native admitted method must be selected (not a fallback or test-only helper).
        let census = p.census();
        let fam = if name.starts_with("LSTM") {
            "recurrent::lstm_f32"
        } else if name.starts_with("GRU") {
            "recurrent::gru_f32"
        } else {
            "recurrent::rnn_f32"
        };
        assert!(
            census.iter().any(|(_, m)| m.starts_with(fam)),
            "{name}: native method {fam} not selected, census={census:?}"
        );

        let inputs: Vec<(&str, Value)> = case["inputs"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), f32_value(v)))
            .collect();
        let out = p.run(&store, &inputs).unwrap();
        let out_nb = p.run_node_by_node(&store, &inputs).unwrap();
        // Exact key set: all and only the non-empty logical slot names.
        assert_eq!(
            out.len(),
            non_empty.len(),
            "{name}: got keys {:?}",
            out.keys()
        );
        for &k in &non_empty {
            assert!(
                out.contains_key(k),
                "{name}: missing key {k} in {:?}",
                out.keys()
            );
        }
        assert!(
            !out.contains_key(""),
            "{name}: empty output name must not be bound"
        );
        // Folded and node-by-node schedules agree bit-for-bit.
        assert_eq!(out.len(), out_nb.len());
        for (k, v) in &out {
            assert_eq!(
                v, &out_nb[k],
                "{name}: folded vs node-by-node mismatch on {k}"
            );
        }
        // Manifest oracle values match what the caller received under each slot name.
        for (k, want) in case["outputs"].as_object().unwrap() {
            let got = &out[k];
            let (Value::F32(g), Value::F32(w)) = (got, &f32_value(want)) else {
                panic!("expected f32");
            };
            assert_eq!(g.shape(), w.shape());
            for (a, b) in g.iter().zip(w.iter()) {
                let line = |v: f32| {
                    let x = v.to_bits() as i32;
                    if x < 0 {
                        i32::MIN.wrapping_sub(x)
                    } else {
                        x
                    }
                };
                let ulp = line(*a).abs_diff(line(*b));
                assert!(
                    ulp <= 4 || (a - b).abs() <= 1.2e-7,
                    "{name}: value {a} vs oracle {b} outside Bounded band"
                );
            }
        }
    }
}

#[test]
fn optional_layer_norm_and_split_keep_slot_values_and_fold_agreement() {
    let x_vals: Vec<f32> = vec![
        1.0, -2.0, 3.0, 4.0, -5.0, 6.0, 0.5, 2.5, -1.5, 7.0, 3.5, -0.5,
    ];
    let run = |hex_s: &str, feed: bool| {
        let bytes = hex_bytes(hex_s);
        let src = SourceInventory::from_bytes(&bytes).unwrap();
        let facts = tract_facts(&bytes, &[])
            .map_err(|e| Refusal::Frontend(format!("{e:?}")))
            .unwrap();
        let g = OnnxGraph::build(&src, &facts).unwrap();
        let reg = registry();
        let store = FrameStore::new(revisions(&src, &reg, &g));
        let p = resolve(&src, g, &reg, &store).unwrap();
        let x = Value::F32(ArrayD::from_shape_vec(IxDyn(&[2, 6]), x_vals.clone()).unwrap());
        let inputs: Vec<(&str, Value)> = if feed { vec![("X", x)] } else { vec![] };
        let out = p.run(&store, &inputs).unwrap();
        let out_nb = p.run_node_by_node(&store, &inputs).unwrap();
        assert_eq!(out.len(), out_nb.len());
        for (k, v) in &out {
            assert_eq!(v, &out_nb[k], "folded vs node-by-node mismatch on {k}");
        }
        out
    };

    let full = run("080e3af5010a4b0a01580a01530a014212015912044d65616e1209496e765374644465761a026e3022124c617965724e6f726d616c697a6174696f6e2a140a046178697318ffffffffffffffffff01a001021201672a210806100122180000c03f0000003f000000400000803f000040400000803e4201532a21080610012218cdcccc3dcdcc4cbe9a99993e00000000cdccccbe0000003f4201425a130a0158120e0a0c080112080a0208020a02080662130a0159120e0a0c080112080a0208020a02080662160a044d65616e120e0a0c080112080a0208020a020801621b0a09496e76537464446576120e0a0c080112080a0208020a02080142040a001012", true);
    assert_eq!(full.len(), 3);
    for key in ["Y", "Mean", "InvStdDev"] {
        assert!(full.contains_key(key));
    }

    // Middle slot "" must not shift InvStdDev onto Mean.
    let gap = run("080e3ad9010a470a01580a01530a014212015912001209496e765374644465761a026e3022124c617965724e6f726d616c697a6174696f6e2a140a046178697318ffffffffffffffffff01a001021201672a210806100122180000c03f0000003f000000400000803f000040400000803e4201532a21080610012218cdcccc3dcdcc4cbe9a99993e00000000cdccccbe0000003f4201425a130a0158120e0a0c080112080a0208020a02080662130a0159120e0a0c080112080a0208020a020806621b0a09496e76537464446576120e0a0c080112080a0208020a02080142040a001012", true);
    assert_eq!(gap.len(), 2);
    assert!(gap.contains_key("Y") && gap.contains_key("InvStdDev") && !gap.contains_key(""));
    assert_eq!(gap["Y"], full["Y"]);
    assert_eq!(gap["InvStdDev"], full["InvStdDev"]);
    assert_ne!(gap["InvStdDev"], full["Mean"]);

    // Trailing "" placeholder omitted after Mean.
    let gap2 = run("080e3acf010a420a01580a01530a014212015912044d65616e12001a026e3022124c617965724e6f726d616c697a6174696f6e2a140a046178697318ffffffffffffffffff01a001021201672a210806100122180000c03f0000003f000000400000803f000040400000803e4201532a21080610012218cdcccc3dcdcc4cbe9a99993e00000000cdccccbe0000003f4201425a130a0158120e0a0c080112080a0208020a02080662130a0159120e0a0c080112080a0208020a02080662160a044d65616e120e0a0c080112080a0208020a02080142040a001012", true);
    assert_eq!(gap2.len(), 2);
    assert_eq!(gap2["Y"], full["Y"]);
    assert_eq!(gap2["Mean"], full["Mean"]);

    // Constant-folded LayerNormalization (fold.rs zip path).
    let const_gap = run("080e3a81020a470a01580a01530a014212015912001209496e765374644465761a026e3022124c617965724e6f726d616c697a6174696f6e2a140a046178697318ffffffffffffffffff01a001021201672a3b08020806100122300000803f000000c000004040000080400000a0c00000c0400000003f000020400000c0bf0000e04000006040000000bf4201582a210806100122180000c03f0000003f000000400000803f000040400000803e4201532a21080610012218cdcccc3dcdcc4cbe9a99993e00000000cdccccbe0000003f42014262130a0159120e0a0c080112080a0208020a020806621b0a09496e76537464446576120e0a0c080112080a0208020a02080142040a001012", false);
    assert_eq!(const_gap.len(), 2);
    assert_eq!(const_gap["Y"], full["Y"]);
    assert_eq!(const_gap["InvStdDev"], full["InvStdDev"]);
}
