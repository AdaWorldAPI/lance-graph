//! The probe computes through `lance-graph-onnx` only. ndarray is used directly
//! for arrays, views and shapes, never for a kernel.

/// `source` without whitespace, comments, and the contents of strings and
/// character literals (a registered field keeps the native path as its name).
fn code_only(source: &str) -> String {
    let c: Vec<char> = source.chars().collect();
    let at = |i: usize, s: &str| s.chars().enumerate().all(|(k, x)| c.get(i + k) == Some(&x));
    let (mut out, mut i) = (String::new(), 0);
    while i < c.len() {
        let raw = (c[i] == 'r'
            && !c[..i]
                .last()
                .is_some_and(|p| p.is_alphanumeric() || *p == '_'))
        .then(|| c[i + 1..].iter().take_while(|&&x| x == '#').count())
        .filter(|h| c.get(i + 1 + h) == Some(&'"'));
        if at(i, "//") {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if at(i, "/*") {
            let mut depth = 0;
            loop {
                match () {
                    () if at(i, "/*") => (depth, i) = (depth + 1, i + 2),
                    () if at(i, "*/") => (depth, i) = (depth - 1, i + 2),
                    () => i += 1,
                }
                if depth == 0 || i >= c.len() {
                    break;
                }
            }
        } else if let Some(hashes) = raw {
            let end = format!("\"{}", "#".repeat(hashes));
            i += hashes + 2;
            while i < c.len() && !at(i, &end) {
                i += 1;
            }
            i += end.len();
        } else if c[i] == '"' {
            i += 1;
            while i < c.len() && c[i] != '"' {
                i += 1 + usize::from(c[i] == '\\');
            }
            i += 1;
        } else if c[i] == '\'' && (c.get(i + 1) == Some(&'\\') || c.get(i + 2) == Some(&'\'')) {
            // A character literal, not a lifetime.
            i += 2 + usize::from(c[i + 1] == '\\');
            while i < c.len() && c[i] != '\'' {
                i += 1;
            }
            i += 1;
        } else {
            if !c[i].is_whitespace() {
                out.push(c[i]);
            }
            i += 1;
        }
    }
    out
}

/// Every use of ndarray's kernel modules, as a path or as a member of a grouped
/// import.
fn direct_calls(source: &str) -> Vec<String> {
    let code = code_only(source);
    let kernel = |m: &str| {
        let name: String = m
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        name == "simd" || name == "hpc"
    };
    let mut found = Vec::new();
    for (i, path) in code.match_indices("ndarray::") {
        let rest = &code[i + path.len()..];
        let hit = match rest.strip_prefix('{') {
            None => kernel(rest),
            Some(group) => {
                let (mut depth, mut start, mut hit) = (0, true, false);
                for (k, c) in group.char_indices() {
                    hit |= depth == 0 && start && kernel(&group[k..]);
                    start = c == ',';
                    depth += i32::from(c == '{') - i32::from(c == '}');
                    if depth < 0 {
                        break;
                    }
                }
                hit
            }
        };
        if hit {
            found.push(code[i..].chars().take(60).collect());
        }
    }
    found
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
fn the_scan_finds_calls_and_ignores_names_and_comments() {
    for call in [
        "ndarray::simd::vsexp(x, y);",
        "use ndarray::{hpc::vml, Axis};",
        "use ndarray::{Axis, simd::vsexp};",
        "use ndarray::{\n    linalg::{Dot, simdish},\n    simd,\n};",
        "let u = \"https://example\"; ndarray::simd::vsexp(x, y);",
        "let q = '\"'; ndarray::hpc::vml::vsexp(x, y);",
        "let r = r#\"a \" b\"#; ndarray::simd::vsexp(x, y);",
    ] {
        assert_eq!(direct_calls(call).len(), 1, "{call}");
    }
    for clean in [
        "/// `ndarray::simd::x`",
        "/* outer /* inner */\nndarray::simd::vsexp(x, y);\n*/",
        "draft(\"ndarray::hpc::vml::vsneg\", 1)",
        "use ndarray::{Axis, ArrayD}; use other::{simd};",
        "fn f<'a>(x: &'a ndarray::ArrayD<f32>) {}",
    ] {
        assert!(direct_calls(clean).is_empty(), "{clean}");
    }
}
