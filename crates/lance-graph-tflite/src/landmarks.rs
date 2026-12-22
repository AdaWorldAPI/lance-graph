//! Landmarks streamed into an int8 graph input at a fixed face radius (EXO-631).
//!
//! The Blendshape graph subtracts the landmark centroid and divides by the mean
//! radius, so its float scores ignore face size and position. Its int8 export
//! does not: the six tensors before that division carry the face size, and a
//! per-tensor grid fits one size only. [`FixedRadius`] removes the size before
//! the first int8 code exists.
//!
//! The landmark lane is borrowed and read in place, optionally through a pointer
//! table (`index`) that picks the graph's points out of a larger mesh. Two folds
//! give the centroid and the mean radius; then each coordinate is written once,
//! as its int8 code. No gathered or rescaled landmark copy exists.

use crate::exec::Prepared;
use crate::kernels::q1;
use crate::model::DType;
use crate::value::{err, Data, KResult, Value};

/// 2-D landmarks read in place: point `i` is `lane[k * stride]`,
/// `lane[k * stride + 1]` with `k = index[i]` (or `k = i` without an index).
/// Both axes must share one unit (pixels), or the radius is not a radius.
#[derive(Debug, Clone, Copy)]
pub struct Landmarks<'a> {
    lane: &'a [f32],
    stride: usize,
    index: Option<&'a [u16]>,
}

/// Where a face sits in its source lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub centroid: [f64; 2],
    /// Mean distance of the points from the centroid.
    pub radius: f64,
}

/// The placement every face is brought to. It must be the placement the int8
/// export was calibrated at; the model file does not record it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedRadius {
    pub radius: f64,
    pub centroid: [f64; 2],
}

/// What [`Landmarks::write_codes`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    /// The face as found in the source lane.
    pub frame: Frame,
    /// Coordinates outside the int8 range. Nonzero means the placement does not
    /// fit the export's input grid.
    pub saturated: usize,
}

impl<'a> Landmarks<'a> {
    /// Packed `x, y` pairs.
    ///
    /// # Errors
    /// See [`Self::strided`].
    pub fn packed(lane: &'a [f32]) -> KResult<Self> {
        Self::strided(lane, 2, None)
    }

    /// Points `stride` floats apart (3 for an `x, y, z` mesh), all of them or
    /// those named by `index`.
    ///
    /// # Errors
    /// A stride below 2, a lane that is not whole points, no points, or an index
    /// past the lane.
    pub fn strided(lane: &'a [f32], stride: usize, index: Option<&'a [u16]>) -> KResult<Self> {
        if stride < 2 || !lane.len().is_multiple_of(stride) {
            return err(format!(
                "{} floats are not whole points of stride {stride} (at least 2)",
                lane.len()
            ));
        }
        let points = lane.len() / stride;
        if let Some(&k) = index.and_then(|ix| ix.iter().find(|&&k| usize::from(k) >= points)) {
            return err(format!("landmark index {k} is past {points} points"));
        }
        let lm = Self {
            lane,
            stride,
            index,
        };
        if lm.is_empty() {
            return err("no landmarks");
        }
        Ok(lm)
    }

    /// Number of points read.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index
            .map_or(self.lane.len() / self.stride, <[u16]>::len)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn point(&self, i: usize) -> [f64; 2] {
        let k = self.index.map_or(i, |ix| usize::from(ix[i])) * self.stride;
        [f64::from(self.lane[k]), f64::from(self.lane[k + 1])]
    }

    /// Centroid and mean radius, folded over the lane.
    ///
    /// # Errors
    /// A non-finite coordinate, or all points in one place (no radius).
    pub fn frame(&self) -> KResult<Frame> {
        let n = self.len() as f64;
        let s = (0..self.len()).fold([0f64; 2], |s, i| {
            let p = self.point(i);
            [s[0] + p[0], s[1] + p[1]]
        });
        let centroid = [s[0] / n, s[1] / n];
        let radius = (0..self.len()).fold(0f64, |r, i| {
            let p = self.point(i);
            let (x, y) = (p[0] - centroid[0], p[1] - centroid[1]);
            r + (x * x + y * y).sqrt()
        }) / n;
        // A NaN or infinity in any coordinate reaches the radius.
        if !radius.is_finite() || radius <= 0.0 {
            return err(format!("landmarks have no usable radius ({radius})"));
        }
        Ok(Frame { centroid, radius })
    }

    /// Write every coordinate once into `out` as its int8 code on the grid
    /// `(scale, zero_point)`, with the face placed at `at`. Rounds half away
    /// from zero and saturates, as TFLite QUANTIZE does.
    ///
    /// # Errors
    /// An output of the wrong length, an unusable placement or scale, or
    /// [`Self::frame`]'s errors. `out` is untouched on error.
    pub fn write_codes(
        &self,
        at: FixedRadius,
        (scale, zero_point): (f32, i32),
        out: &mut [i8],
    ) -> KResult<Placed> {
        if out.len() != 2 * self.len() {
            return err(format!(
                "{} landmarks need {} codes, the output holds {}",
                self.len(),
                2 * self.len(),
                out.len()
            ));
        }
        let usable = |v: f64| v.is_finite() && v > 0.0;
        if !usable(at.radius)
            || !usable(f64::from(scale))
            || !at.centroid.iter().all(|c| c.is_finite())
        {
            return err(format!("unusable placement {at:?} at scale {scale}"));
        }
        let frame = self.frame()?;
        let scale = f64::from(scale);
        let gain = at.radius / (frame.radius * scale);
        let zero = at.centroid.map(|c| c / scale);
        let mut saturated = 0;
        for (i, codes) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let p = self.point(i);
            for d in 0..2 {
                let c =
                    ((p[d] - frame.centroid[d]) * gain + zero[d]).round() + f64::from(zero_point);
                saturated += usize::from(!(-128.0..=127.0).contains(&c));
                codes[d] = c.clamp(-128.0, 127.0) as i8;
            }
        }
        Ok(Placed { frame, saturated })
    }
}

impl Prepared<'_> {
    /// The main graph's single int8 input, filled from `landmarks` with the face
    /// placed at `at`, on the input tensor's own grid.
    ///
    /// # Errors
    /// A graph whose only input is not a per-tensor int8 tensor of two codes per
    /// landmark, or [`Landmarks::write_codes`]'s errors.
    pub fn landmark_input(
        &self,
        landmarks: Landmarks<'_>,
        at: FixedRadius,
    ) -> KResult<(Value, Placed)> {
        let g = &self.model.subgraphs[0];
        let [input] = g.inputs[..] else {
            return err(format!(
                "the graph takes {} inputs, not one",
                g.inputs.len()
            ));
        };
        let t = &g.tensors[input as usize];
        if t.dtype != DType::I8 {
            return err(format!(
                "graph input '{}' is {:?}, not int8",
                t.name, t.dtype
            ));
        }
        let shape: Vec<usize> = t.shape.iter().map(|&d| d.max(0) as usize).collect();
        // The register the graph reads: the one buffer this path allocates.
        let mut codes = vec![0i8; shape.iter().product()];
        let placed = landmarks.write_codes(at, q1(t)?, &mut codes)?;
        Ok((
            Value {
                shape,
                data: Data::I8(codes),
            },
            placed,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: (f32, i32) = (2.0, -11);
    const AT: FixedRadius = FixedRadius {
        radius: 100.0,
        centroid: [0.0; 2],
    };

    /// Four points, 3 from their centroid (10, 20).
    const CROSS: [f32; 8] = [13.0, 20.0, 7.0, 20.0, 10.0, 23.0, 10.0, 17.0];

    /// An irregular 40-point face; `(k, dx, dy)` rescale and move it.
    fn face(k: f32, dx: f32, dy: f32) -> Vec<f32> {
        (0..40u16)
            .flat_map(|i| {
                let a = f32::from(i) * 0.61;
                let r = 20.0 + f32::from(i * 7 % 13);
                [k * r * a.cos() + dx, k * r * a.sin() + dy]
            })
            .collect()
    }

    fn codes(lane: &[f32], at: FixedRadius) -> (Vec<i8>, Placed) {
        let lm = Landmarks::packed(lane).expect("points");
        let mut out = vec![0; lane.len()];
        let p = lm.write_codes(at, GRID, &mut out).expect("codes");
        (out, p)
    }

    #[test]
    fn a_known_face_gets_the_codes_worked_out_by_hand() {
        let (c, p) = codes(&CROSS, AT);
        // 3 -> radius 100 -> 100 / 2 = 50 steps, zero point -11.
        assert_eq!(c, [39, -11, -61, -11, -11, 39, -11, -61]);
        assert_eq!(p.frame.centroid, [10.0, 20.0]);
        assert_eq!((p.frame.radius, p.saturated), (3.0, 0));
        // The target centroid moves every x by 10 / 2 and every y by -20 / 2.
        let moved = FixedRadius {
            centroid: [10.0, -20.0],
            ..AT
        };
        assert_eq!(codes(&CROSS, moved).0, [44, -21, -56, -21, -6, 29, -6, -71]);
    }

    #[test]
    fn codes_ignore_size_and_position_but_not_shape() {
        let (base, _) = codes(&face(1.0, 0.0, 0.0), AT);
        assert!(base.iter().collect::<std::collections::BTreeSet<_>>().len() > 40);
        for (k, dx, dy) in [
            (0.25, 0.0, 0.0),
            (4.0, 0.0, 0.0),
            (1.0, 256.0, -64.0),
            (2.0, 512.0, 128.0),
        ] {
            let (c, p) = codes(&face(k, dx, dy), AT);
            let off = c.iter().zip(&base).map(|(a, b)| a.abs_diff(*b)).max();
            // f32 landmarks far from the origin lose low bits: at most one code.
            assert!(off <= Some(1), "k {k}: {off:?}");
            assert_eq!(p.saturated, 0);
        }
        let mut other = face(1.0, 0.0, 0.0);
        other[1] += 15.0;
        let off = codes(&other, AT)
            .0
            .iter()
            .zip(&base)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(off > Some(5), "a moved landmark must show: {off:?}");
    }

    #[test]
    fn a_pointer_table_over_a_mesh_equals_the_gathered_points() {
        let packed = face(1.0, 300.0, 200.0);
        // The same points reversed in an x, y, z mesh, with decoys in between.
        let mut mesh = Vec::new();
        for p in packed.as_chunks::<2>().0.iter().rev() {
            mesh.extend([p[0], p[1], 9e9, -5e3, 7e3, 1.0]);
        }
        let index: Vec<u16> = (0..40).rev().map(|i| i * 2).collect();
        let lm = Landmarks::strided(&mesh, 3, Some(&index)).expect("mesh");
        let mut out = vec![0; 80];
        lm.write_codes(AT, GRID, &mut out).expect("codes");
        // The folds visit the same points in the same order.
        assert_eq!(out, codes(&packed, AT).0);
    }

    #[test]
    fn a_placement_that_does_not_fit_the_grid_is_counted() {
        let wide = FixedRadius {
            radius: 1000.0,
            ..AT
        };
        let (c, p) = codes(&CROSS, wide);
        assert_eq!(p.saturated, 4);
        assert_eq!(c, [127, -11, -128, -11, -11, 127, -11, -128]);
    }

    #[test]
    fn unusable_landmarks_are_refused_and_leave_the_output_alone() {
        let refused = |lane: &[f32], at, grid, n| {
            let mut out = vec![7i8; n];
            let r = Landmarks::packed(lane).and_then(|lm| lm.write_codes(at, grid, &mut out));
            assert!(r.is_err(), "{lane:?} {at:?} {grid:?}");
            assert!(out.iter().all(|&c| c == 7));
        };
        refused(&[], AT, GRID, 0);
        refused(&[1.0, 2.0, 3.0], AT, GRID, 3);
        refused(&[5.0; 8], AT, GRID, 8);
        refused(&[1.0, f32::NAN, 3.0, 4.0], AT, GRID, 4);
        refused(&[1.0, 2.0, f32::INFINITY, 4.0], AT, GRID, 4);
        refused(&CROSS, AT, GRID, 6);
        refused(&CROSS, AT, (0.0, 0), 8);
        refused(&CROSS, FixedRadius { radius: 0.0, ..AT }, GRID, 8);
        assert!(Landmarks::strided(&CROSS, 1, None).is_err());
        assert!(Landmarks::strided(&CROSS, 2, Some(&[0, 4])).is_err());
        assert!(Landmarks::strided(&CROSS, 2, Some(&[])).is_err());
        assert!(Landmarks::strided(&CROSS, 2, Some(&[0, 3])).is_ok());
    }
}
