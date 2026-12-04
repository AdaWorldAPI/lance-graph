//! EasyOCR recognizer glue: grey PGM → `[1, 64, 800, 1]` uint8 input, the
//! certified per-operator rounding plan, and greedy CTC decoding.
//!
//! The preprocessing is a port of `tools/oracle.py` (bilinear, half-pixel
//! centres, ties-to-even rounding, height 64 keeping the aspect ratio, right
//! padding with the last column); `examples/recognize.rs` checks it byte for
//! byte against the oracle's `input.u8`.

use crate::exec::{Hook, Site};
use crate::kernels::{self, Config, Operand, Rounding};
use crate::model::{Builtin, DType, Op, Tensor};
use crate::value::{KResult, Value};

/// EasyOCR `english_g2` character set; class 0 is the CTC blank, class
/// `i + 1` is `CHARSET[i]`.
pub const CHARSET: &str =
    "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ \u{20ac}ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

pub const HEIGHT: usize = 64;
pub const WIDTH: usize = 800;

/// Read a binary grey PGM (`P5`, maxval 255).
///
/// # Errors
/// A malformed header.
pub fn read_pgm(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut fields = Vec::new();
    let mut pos = 0;
    while fields.len() < 4 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return Err("truncated PGM header".into());
        }
        fields.push(String::from_utf8_lossy(&bytes[start..pos]).into_owned());
    }
    if fields[0] != "P5" || fields[3] != "255" {
        return Err(format!("unsupported PGM header {fields:?}"));
    }
    let w: usize = fields[1].parse().map_err(|_| "width")?;
    let h: usize = fields[2].parse().map_err(|_| "height")?;
    pos += 1; // the single whitespace byte after maxval
    let data = bytes
        .get(pos..pos + w * h)
        .ok_or("truncated PGM data")?
        .to_vec();
    Ok((w, h, data))
}

/// Resize to height 64 (aspect kept, width capped at 800) and pad right
/// with the last column: the oracle's preprocessing, bit for bit.
#[must_use]
pub fn preprocess(w: usize, h: usize, img: &[u8]) -> Vec<u8> {
    let nw = (((w * HEIGHT) as f64 / h as f64).ceil() as usize).clamp(1, WIDTH);
    let axis = |n_out: usize, n_in: usize| -> Vec<(usize, usize, f64)> {
        (0..n_out)
            .map(|i| {
                let s = (i as f64 + 0.5) * n_in as f64 / n_out as f64 - 0.5;
                let f = s.floor();
                let lo = (f as i64).clamp(0, n_in as i64 - 1) as usize;
                let hi = (lo + 1).min(n_in - 1);
                (lo, hi, (s - f).clamp(0.0, 1.0))
            })
            .collect()
    };
    let ys = axis(HEIGHT, h);
    let xs = axis(nw, w);
    let px = |y: usize, x: usize| f64::from(img[y * w + x]);
    let mut out = vec![0u8; HEIGHT * WIDTH];
    for (oy, &(y0, y1, fy)) in ys.iter().enumerate() {
        for (ox, &(x0, x1, fx)) in xs.iter().enumerate() {
            let top = px(y0, x0) * (1.0 - fx) + px(y0, x1) * fx;
            let bot = px(y1, x0) * (1.0 - fx) + px(y1, x1) * fx;
            let r = top * (1.0 - fy) + bot * fy;
            out[oy * WIDTH + ox] = r.round_ties_even().clamp(0.0, 255.0) as u8;
        }
        let last = out[oy * WIDTH + nw - 1];
        out[oy * WIDTH + nw..(oy + 1) * WIDTH].fill(last);
    }
    out
}

/// The certified plan in closed form: int8 FULLY_CONNECTED under single
/// rounding (W2), everything else under double rounding (W1). This is the
/// selection the per-site registers made on every certified stratum.
pub struct CertifiedPlan;

impl Hook for CertifiedPlan {
    fn replace(
        &mut self,
        _site: Site,
        op: &Op,
        ins: &[Option<Operand>],
        outs: &[&Tensor],
    ) -> Option<KResult<Vec<Value>>> {
        let int8_fc = op.op == Builtin::FullyConnected
            && ins
                .first()
                .and_then(Option::as_ref)
                .is_some_and(|o| o.value.dtype() == DType::I8);
        let rounding = if int8_fc {
            Rounding::Single
        } else {
            Rounding::Double
        };
        Some(kernels::eval(op, ins, outs, Config { rounding }))
    }
}

/// Greedy CTC over `[1, T, C]` uint8 scores: argmax per step (first index
/// wins a tie), collapse repeats, drop the blank.
#[must_use]
pub fn ctc_decode(codes: &[u8], classes: usize) -> String {
    let charset: Vec<char> = CHARSET.chars().collect();
    let mut out = String::new();
    let mut prev = 0usize;
    for row in codes.chunks(classes) {
        let mut best = 0usize;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        if best != prev && best != 0 {
            if let Some(&c) = charset.get(best - 1) {
                out.push(c);
            }
        }
        prev = best;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charset_has_96_classes_plus_blank() {
        assert_eq!(CHARSET.chars().count(), 96);
    }

    #[test]
    fn ctc_collapses_repeats_and_drops_blank() {
        // classes: 0 blank, 1 '0', 2 '1'; steps: '0' '0' blank '0' '1'
        let rows = [[0u8, 9, 0], [0, 9, 0], [9, 0, 0], [0, 9, 0], [0, 0, 9]];
        let flat: Vec<u8> = rows.iter().flatten().copied().collect();
        assert_eq!(ctc_decode(&flat, 3), "001");
    }
}
