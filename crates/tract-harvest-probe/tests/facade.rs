//! The probe computes through `lance-graph-onnx` only. ndarray is used directly
//! for arrays, views and shapes, never for a kernel.

/// Lines that name ndarray's kernel modules outside a comment and outside a
/// string (a registered field keeps the native path as its name).
fn direct_calls(source: &str) -> Vec<String> {
    let kernel = |code: &str| {
        let c: String = code.split_whitespace().collect();
        [
            "ndarray::simd",
            "ndarray::hpc",
            "ndarray::{simd",
            "ndarray::{hpc",
        ]
        .iter()
        .any(|p| c.contains(p))
    };
    source
        .lines()
        .filter(|l| {
            let code = l.split("//").next().unwrap_or("");
            // Even pieces of a split at quotes lie outside strings.
            kernel(&code.split('"').step_by(2).collect::<String>())
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn every_kernel_is_called_through_lance_graph_onnx() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut files = 0;
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path();
        let found = direct_calls(&std::fs::read_to_string(&path).unwrap());
        assert!(
            found.is_empty(),
            "{}: give these a name in lance-graph-onnx: {found:#?}",
            path.display()
        );
        files += 1;
    }
    assert!(files > 10, "{files} files read");
}

#[test]
fn the_scan_finds_a_call_and_ignores_names_and_comments() {
    assert_eq!(
        direct_calls("    ndarray::simd::vsexp(x, y);\nuse ndarray::{hpc::vml, Axis};").len(),
        2
    );
    assert!(direct_calls(
        "/// `ndarray::simd::x`\ndraft(\"ndarray::hpc::vml::vsneg\", 1),\nuse ndarray::Axis;"
    )
    .is_empty());
}
