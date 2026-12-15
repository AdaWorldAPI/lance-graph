//! TFLite float32 builtins as a hardcoded behaviour lens, `0xFFFF :: 0xF301`.
//!
//! Hardcoded behaviour is `0xFFFF :: 0xF###` and only DT64 registers it, from
//! compiled tables (C1, D15''). This module is that table for the TFLite
//! schema v3 builtins that `lance-graph-tflite` certified bit-exact on
//! MediaPipe Blendshape V2 (182 of 182 operator sites, PR C), with float32
//! reference-kernel semantics (LiteRT `BUILTIN_REF`).
//!
//! # What is decided
//!
//! - **Range.** `0xF3__` is the TensorFlow family, TFLite included (plan
//!   `d-dt64-7-behaviour-addressing-registration-v1.md`, O7). `0xF300` is
//!   deliberately not used: `tests/bind_store.rs` uses `0xFFFF_F300` as its
//!   unknown-lens fixture.
//! - **Registration.** DT64 registers the lens from this compiled table
//!   ([`declare_tflite_f32`]); like the rest of this crate it executes
//!   nothing.
//! - **Position binds; labels are aliases.** Identity of a word is the lens
//!   classid plus its position in [`TFLITE_F32_WORDS`]. The TFLite builtin
//!   code is evidence carried alongside, not the identity. Positions are
//!   dense and never reordered; a changed table is a new classid or revision.
//! - **Datatype belongs to the lens, not the word.** This lens is TFLite
//!   float32 semantics. An int8 lens would be a separate classid.
//!
//! # What is NOT done (OPEN)
//!
//! - Plan Q1 (OGAR mint versus DT64 registration) is not reconciled.
//! - The D-DT64-7 gate "when a TFLite surface lands" is undefined.
//! - Plan Q2 (a model graph as a registered method) is open: no class or
//!   method is registered here, only the lens.
//! - No ONNX (`F2__`) word sharing is claimed.
//! - `resolve_algebra` does not detect a swap of two equal-arity words
//!   (a known finding); only an arity change is caught.

use lance_graph_contract::class_view::{ClassId, ClassView};
use lance_graph_contract::ogar_codebook::{compose_classid, HARDCODED_BEHAVIOUR};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};

use crate::{BindStore, Extent, Refusal, SchemaRev};

/// The TFLite float32 lens, `0xFFFF :: 0xF301`.
pub const TFLITE_F32_LENS: u32 = compose_classid(HARDCODED_BEHAVIOUR, 0xF301);

/// Revision of [`TFLITE_F32_LENS`].
pub const TFLITE_F32_REV: SchemaRev = SchemaRev(1);

/// One word of [`TFLITE_F32_LENS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TfliteWord {
    /// The schema `BuiltinOperator` code: evidence, not identity.
    pub builtin_code: i32,
    /// The operator's input count as this lens admits it.
    pub arity: u8,
    /// Every name a view may give this position: the schema name first, then
    /// the `lance-graph-tflite` `Builtin` variant name.
    pub aliases: &'static [&'static str],
}

const fn w(builtin_code: i32, arity: u8, aliases: &'static [&'static str]) -> TfliteWord {
    TfliteWord {
        builtin_code,
        arity,
        aliases,
    }
}

/// The words, by position. Positions never move.
pub const TFLITE_F32_WORDS: [TfliteWord; 17] = [
    w(0, 2, &["ADD", "Add"]),
    w(41, 2, &["SUB", "Sub"]),
    w(18, 2, &["MUL", "Mul"]),
    w(42, 2, &["DIV", "Div"]),
    w(99, 2, &["SQUARED_DIFFERENCE", "SquaredDifference"]),
    w(59, 1, &["NEG", "Neg"]),
    w(75, 1, &["SQRT", "Sqrt"]),
    w(76, 1, &["RSQRT", "Rsqrt"]),
    w(14, 1, &["LOGISTIC", "Logistic"]),
    // (input, axes)
    w(40, 2, &["MEAN", "Mean"]),
    w(74, 2, &["SUM", "Sum"]),
    // (input, filter, bias)
    w(3, 3, &["CONV_2D", "Conv2d"]),
    // float16 -> float32 only in this lens
    w(6, 1, &["DEQUANTIZE", "Dequantize"]),
    w(39, 2, &["TRANSPOSE", "Transpose"]),
    w(22, 2, &["RESHAPE", "Reshape"]),
    w(45, 4, &["STRIDED_SLICE", "StridedSlice"]),
    // binary form only; other input counts are not this word
    w(2, 2, &["CONCATENATION", "Concatenation"]),
];

/// The position whose aliases include `label`, if exactly one does.
#[must_use]
pub fn position_of(label: &str) -> Option<u8> {
    let mut hits = TFLITE_F32_WORDS
        .iter()
        .enumerate()
        .filter(|(_, w)| w.aliases.contains(&label));
    match (hits.next(), hits.next()) {
        (Some((p, _)), None) => u8::try_from(p).ok(),
        _ => None,
    }
}

/// The position carrying schema builtin `code`, if one does.
#[must_use]
pub fn position_of_builtin(code: i32) -> Option<u8> {
    TFLITE_F32_WORDS
        .iter()
        .position(|w| w.builtin_code == code)
        .and_then(|p| u8::try_from(p).ok())
}

/// The arity of each word, by position.
#[must_use]
pub fn tflite_f32_arities() -> Vec<u8> {
    TFLITE_F32_WORDS.iter().map(|w| w.arity).collect()
}

/// The canonical view of [`TFLITE_F32_LENS`]: it answers its lens's words,
/// labelled by schema name, and no other lens has one here.
pub struct TfliteF32View {
    words: Vec<FieldRef>,
}

impl Default for TfliteF32View {
    fn default() -> Self {
        Self::new()
    }
}

impl TfliteF32View {
    #[must_use]
    pub fn new() -> TfliteF32View {
        TfliteF32View {
            words: TFLITE_F32_WORDS
                .iter()
                .map(|w| {
                    let name = w.aliases[0];
                    FieldRef::new(format!("lg:tflite:f301/{name}"), name)
                })
                .collect(),
        }
    }
}

impl ClassView for TfliteF32View {
    fn fields(&self, _class: ClassId) -> &[FieldRef] {
        &[]
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        (lens == TFLITE_F32_LENS).then_some(self.words.as_slice())
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// Bind [`TFLITE_F32_LENS`] in `store`, each word declared with its input
/// count as `arity`. Idempotent; a different earlier binding is refused
/// (`AlgebraImmutable`).
pub fn declare_tflite_f32(store: &mut BindStore) -> Result<(), Refusal> {
    store.declare_algebra(
        TFLITE_F32_LENS,
        TFLITE_F32_REV,
        Extent::DR64_CUBE,
        tflite_f32_arities(),
    )
}
