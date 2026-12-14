//! The TFLite float32 lens (`0xFFFF :: 0xF301`) registers from DT64's compiled
//! table, resolves labels to positions uniquely, and refuses another binding.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use lance_graph_contract::class_view::{is_behaviour_lens, ClassView};
use lance_graph_contract::ogar_codebook::{split_classid, HARDCODED_BEHAVIOUR};
use lance_graph_dt64::tflite::{
    declare_tflite_f32, position_of, position_of_builtin, tflite_f32_arities, TfliteF32View,
    TFLITE_F32_LENS, TFLITE_F32_REV, TFLITE_F32_WORDS,
};
use lance_graph_dt64::{AlgebraRef, BindStore, Extent, Refusal};

#[test]
fn the_lens_sits_in_the_tensorflow_range_and_not_on_the_fixture() {
    let (left, right) = split_classid(TFLITE_F32_LENS);
    assert_eq!(left, HARDCODED_BEHAVIOUR);
    assert_eq!(right & 0xFF00, 0xF300);
    assert!(is_behaviour_lens(TFLITE_F32_LENS));
    assert_ne!(TFLITE_F32_LENS, 0xFFFF_F300);
    assert_eq!(TFLITE_F32_LENS, 0xFFFF_F301);
}

#[test]
fn declaring_is_idempotent_and_every_arity_is_the_table() {
    let mut store = BindStore::new();
    declare_tflite_f32(&mut store).expect("declares");
    declare_tflite_f32(&mut store).expect("idempotent");
    for (p, w) in TFLITE_F32_WORDS.iter().enumerate() {
        let r = AlgebraRef {
            lens: TFLITE_F32_LENS,
            word: u8::try_from(p).unwrap(),
        };
        assert_eq!(store.arity(r), Some(w.arity));
    }
    let past = AlgebraRef {
        lens: TFLITE_F32_LENS,
        word: u8::try_from(TFLITE_F32_WORDS.len()).unwrap(),
    };
    assert_eq!(store.arity(past), None);
}

#[test]
fn a_different_arity_vector_is_refused() {
    let mut store = BindStore::new();
    declare_tflite_f32(&mut store).unwrap();
    let mut other = tflite_f32_arities();
    other[0] = 3;
    assert_eq!(
        store.declare_algebra(TFLITE_F32_LENS, TFLITE_F32_REV, Extent::DR64_CUBE, other),
        Err(Refusal::AlgebraImmutable(TFLITE_F32_LENS))
    );
}

#[test]
fn every_alias_resolves_to_exactly_its_position() {
    for (p, w) in TFLITE_F32_WORDS.iter().enumerate() {
        for a in w.aliases {
            assert_eq!(position_of(a), Some(u8::try_from(p).unwrap()), "{a}");
        }
    }
    for unknown in ["MAX_POOL_2D", "", "conv_2d", "Tanh"] {
        assert_eq!(position_of(unknown), None, "{unknown:?}");
    }
}

#[test]
fn no_alias_appears_under_two_positions() {
    let mut seen = HashSet::new();
    for w in &TFLITE_F32_WORDS {
        for a in w.aliases {
            assert!(seen.insert(*a), "alias {a:?} listed under two positions");
        }
    }
}

#[test]
fn builtin_codes_resolve_and_are_unique() {
    let expect = [
        0, 41, 18, 42, 99, 59, 75, 76, 14, 40, 74, 3, 6, 39, 22, 45, 2,
    ];
    assert_eq!(expect.len(), TFLITE_F32_WORDS.len());
    for (p, code) in expect.iter().enumerate() {
        assert_eq!(TFLITE_F32_WORDS[p].builtin_code, *code);
        assert_eq!(position_of_builtin(*code), Some(u8::try_from(p).unwrap()));
    }
    for code in [17, 114, 28, -1, 1000] {
        assert_eq!(position_of_builtin(code), None, "{code}");
    }
    let codes: HashSet<i32> = TFLITE_F32_WORDS.iter().map(|w| w.builtin_code).collect();
    assert_eq!(codes.len(), TFLITE_F32_WORDS.len());
}

#[test]
fn positions_are_dense_and_the_view_labels_them() {
    assert_eq!(tflite_f32_arities().len(), 17);
    let view = TfliteF32View::new();
    let words = view.lens_fields(TFLITE_F32_LENS).expect("answers its lens");
    assert_eq!(words.len(), 17);
    assert!(view.lens_fields(0xFFFF_F300).is_none());
    assert!(view.fields(0xF301).is_empty());
}

#[test]
fn the_census_row_matches_the_live_declaration() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../lance-graph-r2il/dt64-authority-census.tsv");
    let text = fs::read_to_string(path).expect("census table readable");
    let mut found = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 10, "census row must have 10 columns: {line:?}");
        if cols[0] == "LENS" && cols[1] == "TFLITE_F32_LENS" {
            found.push(cols);
        }
    }
    assert_eq!(found.len(), 1);
    let cols = &found[0];
    let lens = u32::from_str_radix(cols[4].trim_start_matches("0x"), 16).expect("hex lens");
    assert_eq!(lens, TFLITE_F32_LENS);
    assert_eq!(cols[5], TFLITE_F32_REV.0.to_string());
    let arities: Vec<u8> = cols[6]
        .split(',')
        .map(|n| n.parse().expect("decimal arity"))
        .collect();
    assert_eq!(arities, tflite_f32_arities());

    let mut store = BindStore::new();
    declare_tflite_f32(&mut store).unwrap();
    for (p, a) in arities.iter().enumerate() {
        let r = AlgebraRef {
            lens: TFLITE_F32_LENS,
            word: u8::try_from(p).unwrap(),
        };
        assert_eq!(store.arity(r), Some(*a));
    }
}
