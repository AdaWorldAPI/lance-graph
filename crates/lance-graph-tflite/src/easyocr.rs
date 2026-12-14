//! EasyOCR recognizer glue: grey PGM → `[1, 64, 800, 1]` uint8 input, the
//! certified per-operator rounding plan, and greedy CTC decoding.
//!
//! The preprocessing is a port of `tools/oracle.py` (bilinear, half-pixel
//! centres, ties-to-even rounding, height 64 keeping the aspect ratio, right
//! padding with the last column); `examples/recognize.rs` checks it byte for
//! byte against the oracle's `input.u8`.

use crate::exec::{Hook, Prepared, Site};
use crate::kernels::{self, Config, Operand, Rounding};
use crate::model::{Builtin, DType, Op, Tensor};
use crate::value::{Data, KResult, KernelError, Value};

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

/// Resize to height 64 keeping the aspect ratio: bilinear, half-pixel
/// centres, ties-to-even rounding (the oracle's resize). With `cap`, the
/// width is clamped to it, which squeezes a wider line. Returns the width and
/// the `HEIGHT x width` pixels, row-major.
#[must_use]
pub fn resize_h64(w: usize, h: usize, img: &[u8], cap: Option<usize>) -> (usize, Vec<u8>) {
    let natural = ((w * HEIGHT) as f64 / h as f64).ceil() as usize;
    let nw = natural.clamp(1, cap.unwrap_or(usize::MAX));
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
    let mut out = vec![0u8; HEIGHT * nw];
    for (oy, &(y0, y1, fy)) in ys.iter().enumerate() {
        for (ox, &(x0, x1, fx)) in xs.iter().enumerate() {
            let top = px(y0, x0) * (1.0 - fx) + px(y0, x1) * fx;
            let bot = px(y1, x0) * (1.0 - fx) + px(y1, x1) * fx;
            let r = top * (1.0 - fy) + bot * fy;
            out[oy * nw + ox] = r.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    (nw, out)
}

/// One `HEIGHT x WIDTH` model input from columns `start..start + WIDTH` of a
/// resized line, right-padded with the line's last column.
#[must_use]
pub fn window(line: &[u8], nw: usize, start: usize) -> Vec<u8> {
    let mut out = vec![0u8; HEIGHT * WIDTH];
    let take = nw.saturating_sub(start).min(WIDTH);
    for y in 0..HEIGHT {
        let row = &line[y * nw..(y + 1) * nw];
        out[y * WIDTH..y * WIDTH + take].copy_from_slice(&row[start..start + take]);
        let last = row[nw - 1];
        out[y * WIDTH + take..(y + 1) * WIDTH].fill(last);
    }
    out
}

/// Resize to height 64 (aspect kept, width capped at 800) and pad right
/// with the last column: the oracle's preprocessing, bit for bit.
#[must_use]
pub fn preprocess(w: usize, h: usize, img: &[u8]) -> Vec<u8> {
    let (nw, line) = resize_h64(w, h, img, Some(WIDTH));
    window(&line, nw, 0)
}

/// Start columns of the windows covering a line of width `nw`: one window
/// when it fits, otherwise a stride of `WIDTH - overlap` with the last window
/// aligned to the line's right end.
///
/// # Panics
/// If `overlap >= WIDTH`.
#[must_use]
pub fn window_starts(nw: usize, overlap: usize) -> Vec<usize> {
    assert!(
        overlap < WIDTH,
        "overlap {overlap} must be below the window width {WIDTH}"
    );
    if nw <= WIDTH {
        return vec![0];
    }
    let stride = WIDTH - overlap;
    let last = nw - WIDTH;
    let mut starts: Vec<usize> = (0..)
        .map(|k| k * stride)
        .take_while(|&s| s < last)
        .collect();
    starts.push(last);
    starts
}

/// Input column at the centre of output step `t`: two 2x2 max-pools halve the
/// width twice and the final 2x2 VALID convolution covers 8 input columns
/// per step, so step `t` spans columns `4t..4t + 8`.
#[must_use]
pub const fn step_centre(t: usize) -> usize {
    4 * t + 4
}

/// Join the per-window best classes: window `k` keeps the steps whose centre
/// falls before the midpoint of its overlap with window `k + 1` and at or
/// after the midpoint of its overlap with window `k - 1`.
#[must_use]
pub fn stitch(starts: &[usize], best: &[Vec<usize>]) -> Vec<usize> {
    let seam = |k: usize| (starts[k + 1] + starts[k] + WIDTH) / 2;
    let mut out = Vec::new();
    for (k, steps) in best.iter().enumerate() {
        let lo = if k == 0 { 0 } else { seam(k - 1) };
        let hi = if k + 1 == starts.len() {
            usize::MAX
        } else {
            seam(k)
        };
        for (t, &c) in steps.iter().enumerate() {
            let x = starts[k] + step_centre(t);
            if x >= lo && x < hi {
                out.push(c);
            }
        }
    }
    out
}

/// Best class per step of `[T, C]` uint8 scores (first index wins a tie).
#[must_use]
pub fn best_classes(codes: &[u8], classes: usize) -> Vec<usize> {
    codes
        .chunks(classes)
        .map(|row| {
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best
        })
        .collect()
}

/// Greedy CTC over a sequence of best classes: collapse repeats, drop the blank.
#[must_use]
pub fn ctc_collapse(best: &[usize]) -> String {
    let charset: Vec<char> = CHARSET.chars().collect();
    let mut out = String::new();
    let mut prev = 0usize;
    for &c in best {
        if c != prev && c != 0 {
            if let Some(&ch) = charset.get(c - 1) {
                out.push(ch);
            }
        }
        prev = c;
    }
    out
}

/// Recognize one line. With `overlap = None` the line is squeezed into one
/// 800-wide input (the oracle's preprocessing); with `Some(o)` a wider line
/// keeps its aspect ratio and is read in windows overlapping by `o` columns.
///
/// # Errors
/// A kernel error.
pub fn recognize_line(
    p: &Prepared,
    w: usize,
    h: usize,
    img: &[u8],
    overlap: Option<usize>,
) -> KResult<String> {
    let run = |x: Vec<u8>| -> KResult<Vec<usize>> {
        let v = Value {
            shape: vec![1, HEIGHT, WIDTH, 1],
            data: Data::U8(x),
        };
        let (outs, _) = p.run(vec![v], &mut CertifiedPlan)?;
        let classes = *outs[0]
            .shape
            .last()
            .ok_or_else(|| KernelError("rank-0 output".into()))?;
        Ok(best_classes(outs[0].u8()?, classes))
    };
    let Some(overlap) = overlap else {
        return Ok(ctc_collapse(&run(preprocess(w, h, img))?));
    };
    let (nw, line) = resize_h64(w, h, img, None);
    let starts = window_starts(nw, overlap);
    let best = starts
        .iter()
        .map(|&s| run(window(&line, nw, s)))
        .collect::<KResult<Vec<_>>>()?;
    Ok(ctc_collapse(&stitch(&starts, &best)))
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
        Some(kernels::eval(op, ins, outs, Config::parity(rounding)))
    }
}

/// Greedy CTC over `[1, T, C]` uint8 scores: argmax per step (first index
/// wins a tie), collapse repeats, drop the blank.
#[must_use]
pub fn ctc_decode(codes: &[u8], classes: usize) -> String {
    ctc_collapse(&best_classes(codes, classes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charset_has_96_classes_plus_blank() {
        assert_eq!(CHARSET.chars().count(), 96);
    }

    #[test]
    fn windows_cover_the_line_and_end_at_its_right_edge() {
        assert_eq!(window_starts(800, 160), vec![0]);
        assert_eq!(window_starts(801, 160), vec![0, 1]);
        assert_eq!(window_starts(1088, 160), vec![0, 288]);
        assert_eq!(window_starts(2000, 160), vec![0, 640, 1200]);
        for nw in [801, 1088, 1500, 2400] {
            let s = window_starts(nw, 160);
            assert_eq!(
                *s.last().unwrap() + WIDTH,
                nw,
                "last window ends at the line's right edge"
            );
            assert!(
                s.windows(2)
                    .all(|p| p[1] > p[0] && p[1] - p[0] <= WIDTH - 160),
                "{s:?}"
            );
        }
    }

    #[test]
    fn stitch_keeps_each_step_once_and_cuts_at_the_overlap_midpoint() {
        // Two windows: 0..800 and 288..1088. Seam at (288 + 800) / 2 = 544.
        let starts = [0, 288];
        let a: Vec<usize> = (0..199).map(|t| 1000 + t).collect();
        let b: Vec<usize> = (0..199).map(|t| 2000 + t).collect();
        let s = stitch(&starts, &[a, b]);
        // Window 0 keeps centres 4..544 (t = 0..=134), window 1 keeps centres >= 544.
        assert_eq!(s.iter().filter(|&&c| c < 2000).count(), 135);
        assert_eq!(s[134], 1134);
        assert_eq!(s[135], 2000 + (544 - 288 - 4) / 4);
        assert!(s.windows(2).all(|p| p[1] > p[0]), "steps stay in order");
    }

    #[test]
    fn the_capped_path_is_one_window_of_the_capped_resize() {
        let img: Vec<u8> = (0..30 * 301).map(|i| (i * 7 % 251) as u8).collect();
        let (nw, line) = resize_h64(301, 30, &img, Some(WIDTH));
        assert_eq!(preprocess(301, 30, &img), window(&line, nw, 0));
        let (wide, _) = resize_h64(900, 30, &vec![255; 900 * 30], None);
        assert_eq!(wide, 1920, "no cap: aspect kept");
    }

    #[test]
    fn ctc_collapses_repeats_and_drops_blank() {
        // classes: 0 blank, 1 '0', 2 '1'; steps: '0' '0' blank '0' '1'
        let rows = [[0u8, 9, 0], [0, 9, 0], [9, 0, 0], [0, 9, 0], [0, 0, 9]];
        let flat: Vec<u8> = rows.iter().flatten().copied().collect();
        assert_eq!(ctc_decode(&flat, 3), "001");
    }
}
