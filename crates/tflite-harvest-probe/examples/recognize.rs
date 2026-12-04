//! Recognize grey PGM lines with the EasyOCR recognizer on native kernels.
//!
//!   cargo run --release --example recognize -- [--overlap N] <recognizer.tflite> <a.pgm> [<b.pgm> ...]
//!   cargo run --release --example recognize -- --check-preprocess <fixtures/easyocr>
//!
//! Prints `<file stem>\t<text>` per line. Without `--overlap`, a line wider
//! than 800 px at height 64 is squeezed into one input; with `--overlap N` it
//! keeps its aspect ratio and is read in 800-wide windows overlapping by N. `--check-preprocess` compares the
//! Rust preprocessing with every oracle `input.u8` whose source PGM is named
//! in the stratum's `source.txt`.

use std::path::Path;

use tflite_harvest_probe::easyocr::{preprocess, read_pgm, recognize_line};
use tflite_harvest_probe::exec::Prepared;
use tflite_harvest_probe::kernels::{Config, Rounding};
use tflite_harvest_probe::model::decode;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--check-preprocess") {
        let root = Path::new(&args[1]);
        let mut checked = 0;
        for dir in tflite_harvest_probe::fixtures::strata_dirs(root) {
            let Ok(src) = std::fs::read_to_string(dir.join("source.txt")) else {
                continue;
            };
            let (w, h, img) = read_pgm(&std::fs::read(src.trim()).expect("pgm")).expect("parse");
            let ours = preprocess(w, h, &img);
            let want = std::fs::read(dir.join("input.u8")).expect("input.u8");
            let diff = ours.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "{}\t{} of {} bytes differ",
                dir.file_name().unwrap().to_string_lossy(),
                diff,
                want.len()
            );
            checked += 1;
        }
        assert!(checked > 0, "no stratum has a source.txt");
        return;
    }
    let (overlap, args) = match args.first().map(String::as_str) {
        Some("--overlap") => (
            Some(args[1].parse::<usize>().expect("overlap")),
            args[2..].to_vec(),
        ),
        _ => (None, args),
    };
    let bytes = std::fs::read(&args[0]).expect("model");
    let model = decode(&bytes).expect("decode");
    let p = Prepared::new(
        &model,
        Config {
            rounding: Rounding::Double,
        },
    )
    .expect("prepare");
    for path in &args[1..] {
        let (w, h, img) = read_pgm(&std::fs::read(path).expect("pgm")).expect("parse");
        let text = recognize_line(&p, w, h, &img, overlap).expect("run");
        let stem = Path::new(path).file_stem().unwrap().to_string_lossy();
        println!("{stem}\t{text}");
    }
}
