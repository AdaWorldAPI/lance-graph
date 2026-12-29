//! Small next-block auditory response predictor with fixed-size weights.
//! Fit offline on public development strokes with a frozen observer; online
//! updates run only at block boundaries outside the audio callback.

use crate::observer::N_BANDS;

pub const MOTOR_DIM: usize = 3;
pub const FEATURE_DIM: usize = N_BANDS + MOTOR_DIM;
/// Feature units per unit of bow speed. `weights[b][N_BANDS]` is a slope per feature
/// unit; multiply it by this scale to get the slope per unit of bow speed.
pub const BOW_FEATURE_SCALE: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextResponsePredictor {
    pub weights: [[f64; FEATURE_DIM]; N_BANDS],
    pub bias: [f64; N_BANDS],
    pub revision: u64,
}

impl Default for NextResponsePredictor {
    fn default() -> Self {
        Self {
            weights: [[0.0; FEATURE_DIM]; N_BANDS],
            bias: [0.0; N_BANDS],
            revision: 0,
        }
    }
}

impl NextResponsePredictor {
    pub fn snapshot(&self) -> Self {
        *self
    }

    pub fn restore(&mut self, s: &Self) {
        *self = *s;
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn features(
        band_envelope: &[f64; N_BANDS],
        motor: &[f64; MOTOR_DIM],
    ) -> [f64; FEATURE_DIM] {
        let mut f = [0.0; FEATURE_DIM];
        f[..N_BANDS].copy_from_slice(band_envelope);
        // Scale motor channels to O(1) feature magnitudes.
        f[N_BANDS] = motor[0] * BOW_FEATURE_SCALE;
        f[N_BANDS + 1] = motor[1] * 2.0;
        f[N_BANDS + 2] = motor[2] * 5.0;
        f
    }

    pub fn predict(
        &self,
        band_envelope: &[f64; N_BANDS],
        motor: &[f64; MOTOR_DIM],
    ) -> [f64; N_BANDS] {
        let f = Self::features(band_envelope, motor);
        let mut out = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            let mut acc = self.bias[b];
            for j in 0..FEATURE_DIM {
                acc += self.weights[b][j] * f[j];
            }
            out[b] = acc.max(0.0);
        }
        out
    }

    /// Bounded LMS update applied outside the audio callback. Returns gradient norm.
    pub fn online_update(
        &mut self,
        features: &[f64; FEATURE_DIM],
        residual: &[f64; N_BANDS],
        learning_rate: f64,
        max_update_norm: f64,
    ) -> f64 {
        let mut norm2 = 0.0;
        for r in residual.iter() {
            for &fv in features.iter() {
                norm2 += (r * fv) * (r * fv);
            }
        }
        let norm = norm2.sqrt();
        let scale = if norm > max_update_norm && norm > 0.0 {
            max_update_norm / norm
        } else {
            1.0
        };
        for (b, res_b) in residual.iter().enumerate() {
            for (j, &fv) in features.iter().enumerate() {
                let delta = learning_rate * scale * res_b * fv;
                self.weights[b][j] = (self.weights[b][j] + delta).clamp(-8.0, 8.0);
            }
        }
        self.revision += 1;
        norm * scale
    }

    /// Deterministic ridge fit via Gaussian elimination on fixed arrays (public dev data only).
    pub fn fit_ridge(samples: &[([f64; FEATURE_DIM], [f64; N_BANDS])], ridge: f64) -> Self {
        let mut normal = [[0.0; FEATURE_DIM + 1]; FEATURE_DIM];
        let mut rhs = [[0.0; N_BANDS]; FEATURE_DIM];
        for (f, target) in samples {
            for i in 0..FEATURE_DIM {
                for j in 0..FEATURE_DIM {
                    normal[i][j] += f[i] * f[j];
                }
                for b in 0..N_BANDS {
                    rhs[i][b] += f[i] * target[b];
                }
            }
        }
        for (i, row) in normal.iter_mut().enumerate() {
            row[i] += ridge;
        }
        // Solve for each output band (augmented elimination shared on normal matrix).
        let inv_aug = normal;
        // Build inverse via Gauss-Jordan on identity columns appended in small batches:
        // simpler: solve per band directly with partial pivoting.
        let mut model = Self::default();
        for b in 0..N_BANDS {
            let mut m = inv_aug;
            let mut y = [0.0; FEATURE_DIM];
            for i in 0..FEATURE_DIM {
                y[i] = rhs[i][b];
            }
            for col in 0..FEATURE_DIM {
                let mut piv = col;
                for r in (col + 1)..FEATURE_DIM {
                    if m[r][col].abs() > m[piv][col].abs() {
                        piv = r;
                    }
                }
                m.swap(col, piv);
                y.swap(col, piv);
                let d = if m[col][col].abs() < 1e-12 {
                    1e-12
                } else {
                    m[col][col]
                };
                for v in &mut m[col][col..FEATURE_DIM] {
                    *v /= d;
                }
                y[col] /= d;
                for r in 0..FEATURE_DIM {
                    if r != col {
                        let factor = m[r][col];
                        for j in col..FEATURE_DIM {
                            m[r][j] -= factor * m[col][j];
                        }
                        y[r] -= factor * y[col];
                    }
                }
            }
            // weights fitted with bias absorbed via explicit bias term below:
            // feature vector here has no constant column; estimate mean target residual into bias.
            let mut bias_acc = 0.0;
            for (f, t) in samples {
                let mut pred = 0.0;
                for j in 0..FEATURE_DIM {
                    pred += y[j] * f[j];
                }
                bias_acc += t[b] - pred;
            }
            model.bias[b] = (bias_acc / samples.len().max(1) as f64).max(0.0);
            model.weights[b] = y;
        }
        model
    }
}
