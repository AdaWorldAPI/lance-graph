//! The build graph of this crate holds no query engine.

use std::process::Command;

/// FAILS IF: a dependency of this crate, at any depth, brings DataFusion,
/// Lance, Arrow or Parquet into its build.
#[test]
fn the_build_graph_holds_no_engine() {
    let out = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--offline",
            "-e",
            "normal,build",
            "--prefix",
            "none",
        ])
        .args([
            "--manifest-path",
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
        ])
        .output()
        .expect("cargo runs");
    let tree = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && tree.contains("lance-graph-mask-risc v"),
        "no tree: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let engines: Vec<&str> = tree
        .lines()
        .filter(|l| {
            let name = l.split(' ').next().unwrap_or("");
            ["datafusion", "arrow", "parquet"]
                .iter()
                .any(|p| name.starts_with(p))
                || matches!(name, "lance" | "lancedb" | "lance-graph")
        })
        .collect();
    assert!(engines.is_empty(), "{engines:?}");
}
