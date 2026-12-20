//! Offline preparation for direct 1×1 INT8 convolutions on Xavier.
//!
//! The public NVDLA weight format orders a group of 32 filters by 64-channel
//! blocks, filter index, then channel index. This narrow implementation only
//! accepts complete groups. It produces constants, never a task or a launch.
//! See <https://nvdla.org/hw/format.html#weight-format>.
use crate::{Error, Result};

const ROWS: usize = 32;
const COLS: usize = 64;
const LEVELS: f32 = 127.0;

/// One signed 8-bit matrix for a row-normalized 1×1 projection.
#[derive(Debug)]
pub struct Int8Projection {
    /// Filter bytes in NVDLA direct convolution order.
    pub filters: Vec<i8>,
    /// Positive, per-output integer multipliers, in original row order.
    pub multipliers: Vec<i16>,
    /// Common right shift for this entire projection.
    pub shift: u32,
    /// Multiply each output code by this row gain and the input peak.
    pub gains: Vec<f32>,
}

pub(crate) fn projection_len(inputs: usize, outputs: usize) -> Result<usize> {
    if !(COLS..=8192).contains(&inputs)
        || !(ROWS..=8192).contains(&outputs)
        || !inputs.is_multiple_of(COLS)
        || !outputs.is_multiple_of(ROWS)
    {
        return Err(Error::InvalidValue);
    }
    Ok(inputs * outputs)
}

impl Int8Projection {
    /// Pack contiguous output rows of `inputs` FP32 values. Scale each input
    /// vector separately to a peak of 127 before applying the projection.
    /// `clip` is the positive output range after both normalizations.
    ///
    /// Only nonzero finite rows and representable per-channel scales are
    /// supported. A matrix needing another grouping or precision is rejected.
    pub fn pack(weights: &[f32], inputs: usize, clip: f32) -> Result<Self> {
        let outputs = weights
            .len()
            .checked_div(inputs)
            .ok_or(Error::InvalidValue)?;
        if projection_len(inputs, outputs)? != weights.len() || !clip.is_finite() || clip <= 0.0 {
            return Err(Error::InvalidValue);
        }
        let mut filters = vec![0i8; weights.len()];
        let mut gains = Vec::with_capacity(outputs);
        let mut scales = Vec::with_capacity(outputs);
        let mut max_scale = 0.0f32;
        let output_step = clip / LEVELS;
        for (row, values) in weights.chunks_exact(inputs).enumerate() {
            let mut energy = 0.0f64;
            let mut peak = 0.0f32;
            for &x in values {
                energy += f64::from(x) * f64::from(x);
                peak = peak.max(x.abs());
            }
            let norm = energy.sqrt() as f32;
            if !norm.is_normal() {
                return Err(Error::InvalidValue);
            }

            // Preserve each FP32 rounding point. Replacing the reciprocal
            // with 127 / peak changes codes near half-integer boundaries.
            let weight_step = (peak / norm) / LEVELS;
            let inv = 1.0f32 / weight_step;
            let scale = ((1.0f32 / LEVELS) * weight_step) / output_step;
            let gain = norm * output_step;
            if !scale.is_normal() || !gain.is_normal() {
                return Err(Error::Unsupported);
            }
            scales.push(scale);
            gains.push(gain);
            max_scale = max_scale.max(scale);

            let group = (row / ROWS) * ROWS * inputs;
            for (block, cols) in values.chunks_exact(COLS).enumerate() {
                let start = group + (block * ROWS + row % ROWS) * COLS;
                let dst = &mut filters[start..start + COLS];
                for (out, &x) in dst.iter_mut().zip(cols) {
                    *out = ((x / norm) * inv).round_ties_even().clamp(-LEVELS, LEVELS) as i8;
                }
            }
        }

        // Use the largest common five-bit shift for which the truncated
        // positive multipliers still fit a signed 16-bit coefficient.
        let shift = (0..=31)
            .rev()
            .find(|&s| max_scale * ((1u32 << s) as f32) < 32768.0)
            .ok_or(Error::Unsupported)?;
        let multipliers: Vec<i16> = scales
            .into_iter()
            .map(|s| (s * ((1u32 << shift) as f32)) as i16)
            .collect();
        if multipliers.contains(&0) {
            return Err(Error::Unsupported);
        }
        Ok(Self {
            filters,
            multipliers,
            shift,
            gains,
        })
    }
}
