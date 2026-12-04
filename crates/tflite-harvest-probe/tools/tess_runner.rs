use std::path::Path;
use tesseract_core::DictLite;
use tesseract_ocr::LstmRecognizer;
// usage: tess-runner <model_dir> [--dict] <img.pgm>...   (prints `stem<TAB>text` per image, the format score_lanes.py reads)
fn main() {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let m = a.remove(0);
    let dict = a.first().map(|s| s == "--dict").unwrap_or(false);
    if dict { a.remove(0); }
    let p = |f: &str| Path::new(&m).join(f);
    let r = LstmRecognizer::from_components(&std::fs::read(p("eng.lstm")).unwrap(),
        &std::fs::read_to_string(p("eng.lstm-unicharset")).unwrap(),
        &std::fs::read(p("eng.lstm-recoder")).unwrap()).unwrap();
    for img in a {
        let t = if dict {
            let d = DictLite::from_components(&std::fs::read(p("eng.lstm-word-dawg")).unwrap(),
                &std::fs::read(p("eng.lstm-punc-dawg")).unwrap(),
                &std::fs::read(p("eng.lstm-number-dawg")).unwrap()).unwrap();
            r.recognize_image_file_with_dict(Path::new(&img), d).unwrap().1
        } else { r.recognize_image_file(Path::new(&img)).unwrap().1 };
        let stem = Path::new(&img).file_stem().unwrap().to_string_lossy().into_owned();
        println!("{stem}\t{t}");
    }
}
