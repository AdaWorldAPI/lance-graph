//! Regression tests for review findings on PR #2531 / #2532 (ONNX Resize,
//! TopK and DFT). Models are embedded directly and expected values come from
//! ONNX Runtime 1.32.0, so `single.json` and `regenerate-and-diff` are untouched.

use dr_math_binding_probe::FrameStore;
use ndarray::{ArrayD, IxDyn};
use tract_harvest_probe::dr3::{tract_facts, OnnxGraph};
use tract_harvest_probe::plan::{resolve, revisions};
use tract_harvest_probe::registry::registry;
use tract_harvest_probe::source::SourceInventory;
use tract_harvest_probe::value::Value;


fn run_model(hex_s: &str, inputs: &[(&str, Value)]) -> Vec<(String, Value)> {
    let mut bytes = Vec::new();
    let s = hex_s;
    for i in (0..s.len()).step_by(2) {
        bytes.push(u8::from_str_radix(&s[i..i + 2], 16).unwrap());
    }
    let src = SourceInventory::from_bytes(&bytes).unwrap();
    let facts = tract_facts(&bytes, &[]).map_err(|e| format!("{e:?}")).unwrap();
    let g = OnnxGraph::build(&src, &facts).unwrap();
    let reg = registry();
    let store = FrameStore::new(revisions(&src, &reg, &g));
    let p = resolve(&src, g, &reg, &store).expect("resolve should admit model");
    p.run(&store, inputs).expect("run should succeed")
}

#[test]
fn resize_pytorch_half_pixel_singleton_matches_ort() {
    for (hex_s, want) in [
        ("08083abd010a640a0278300a000a0263320a00120279302206526573697a652a370a1e636f6f7264696e6174655f7472616e73666f726d6174696f6e5f6d6f646522127079746f7263685f68616c665f706978656ca001032a110a046d6f646522066c696e656172a00103120d726573697a655f7363616c65732a1a08041001420263324a100000803f0000803f0000803f0000803e5a1c0a02783012160a14080112100a0208010a0208010a0208010a020805620c0a02793012060a040801120042040a00100d", [10.0]),
        ("08083acc010a640a0278300a000a000a026333120279302206526573697a652a370a1e636f6f7264696e6174655f7472616e73666f726d6174696f6e5f6d6f646522127079746f7263685f68616c665f706978656ca001032a110a046d6f646522066c696e656172a00103120c726573697a655f73697a65732a2a08041007420263334a2001000000000000000100000000000000010000000000000001000000000000005a1c0a02783012160a14080112100a0208010a0208010a0208010a020805620c0a02793012060a040801120042040a00100d", [10.0]),
    ] {
        let x = Value::F32(ArrayD::from_shape_vec(IxDyn(&[1, 1, 1, 5]), vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap());
        let out = run_model(hex_s, &[("x0", x)]);
        match &out.iter().find(|(n, _)| n == "y0").unwrap().1 {
            Value::F32(a) => {
                assert_eq!(a.shape(), &[1, 1, 1, 1]);
                assert_eq!(a.iter().copied().collect::<Vec<_>>(), want);
            }
            other => panic!("expected f32 resize output, got {other:?}"),
        }
    }
}

#[test]
fn top_k_signed_zero_matches_ort_lower_index() {
    {
        let x = Value::F32(ArrayD::from_shape_vec(IxDyn(&[2]), vec![-0.0f32, 0.0f32]).unwrap());
        let out = run_model("08083a9b010a420a0278300a02633112017612036964782204546f704b2a0b0a04617869731800a001022a0e0a076c6172676573741801a001022a0d0a06736f727465641801a001021213746f706b5f6e65675f7a65726f5f66697273742a1208011007420263314a0801000000000000005a100a027830120a0a08080112040a020802620b0a017612060a0408011200620d0a0369647812060a040807120042040a00100d", &[("x0", x)]);
        match (&out.iter().find(|(n, _)| n == "v").unwrap().1, &out.iter().find(|(n, _)| n == "idx").unwrap().1) {
            (Value::F32(val), Value::I64(idx)) => {
                assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![0i64]);
                assert_eq!(val.iter().next().unwrap().to_bits(), 0x8000_0000u32);
            }
            other => panic!("unexpected TopK outputs: {other:?}"),
        }
    }
    {
        let x = Value::F32(ArrayD::from_shape_vec(IxDyn(&[2]), vec![0.0f32, -0.0f32]).unwrap());
        let out = run_model("08083a9b010a420a0278300a02633112017612036964782204546f704b2a0b0a04617869731800a001022a0e0a076c6172676573741801a001022a0d0a06736f727465641801a001021213746f706b5f706f735f7a65726f5f66697273742a1208011007420263314a0801000000000000005a100a027830120a0a08080112040a020802620b0a017612060a0408011200620d0a0369647812060a040807120042040a00100d", &[("x0", x)]);
        match (&out.iter().find(|(n, _)| n == "v").unwrap().1, &out.iter().find(|(n, _)| n == "idx").unwrap().1) {
            (Value::F32(val), Value::I64(idx)) => {
                assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![0i64]);
                assert_eq!(val.iter().next().unwrap().to_bits(), 0x0u32);
            }
            other => panic!("unexpected TopK outputs: {other:?}"),
        }
    }
}

#[test]
fn dft_zero_batch_runs_to_empty_output_without_panic() {
    let x = Value::F32(ArrayD::from_shape_vec(IxDyn(&[0, 8, 1]), Vec::new()).unwrap());
    let out = run_model("08083a750a3b0a0278301202793022034446542a0b0a04617869731801a001022a0e0a07696e76657273651800a001022a0f0a086f6e6573696465641800a00102120e6466745f7a65726f5f62617463685a180a02783012120a100801120c0a0208000a0208080a020801620c0a02793012060a040801120042040a001011", &[("x0", x)]);
    match &out.iter().find(|(n, _)| n == "y0").unwrap().1 {
        Value::F32(a) => {
            assert_eq!(a.shape(), &[0, 8, 2]);
            assert_eq!(a.len(), 0);
        }
        other => panic!("expected f32 DFT output, got {other:?}"),
    }
}
