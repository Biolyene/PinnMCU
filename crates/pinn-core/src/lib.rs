// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Physics-Informed Neural Networks (PINN) with borrowed weights and caller-owned memory.
//! Weights are borrowed directly from flash (or a mutable RAM copy for on-device training).
//! Supports exact second-order forward-jet and reverse-over-jet automatic differentiation
//! with zero heap allocation and no operating system dependency.
#![no_std]
#![forbid(unsafe_code)]

mod jet;
pub mod pde;
mod train;

pub use pde::{Pde, PdePoint, PdeTerms};
pub use train::{
    pinn_apply, pinn_train_data, pinn_train_pde, Optimizer, TrainConfig, TrainSize, Trainable,
};

/// Smooth activation function supporting exact derivatives up to 3rd order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Activation {
    Tanh = 0,
    Sin = 1,
    SiLU = 2,
}

impl Activation {
    #[inline]
    pub fn from_u8(v: u8) -> Result<Self, Error> {
        match v {
            0 => Ok(Self::Tanh),
            1 => Ok(Self::Sin),
            2 => Ok(Self::SiLU),
            _ => Err(Error::Format),
        }
    }

    #[inline]
    pub(crate) fn eval(self, z: f32) -> f32 {
        match self {
            Self::Tanh => libm::tanhf(z),
            Self::Sin => libm::sinf(z),
            Self::SiLU => z * sigmoid(z),
        }
    }

    /// Returns `(s, s', s'')` at `z`.
    #[inline]
    pub(crate) fn eval_jet(self, z: f32) -> (f32, f32, f32) {
        match self {
            Self::Tanh => {
                let t = libm::tanhf(z);
                let q = 1.0 - t * t;
                (t, q, -2.0 * t * q)
            }
            Self::Sin => {
                let s = libm::sinf(z);
                let c = libm::cosf(z);
                (s, c, -s)
            }
            Self::SiLU => {
                let p = sigmoid(z);
                let d1 = p * (1.0 - p);
                let d2 = d1 * (1.0 - 2.0 * p);
                (z * p, p + z * d1, 2.0 * d1 + z * d2)
            }
        }
    }

    /// Returns `(s', s'', s''')` at `z`.
    #[inline]
    pub(crate) fn eval_derivs(self, z: f32) -> (f32, f32, f32) {
        match self {
            Self::Tanh => {
                let t = libm::tanhf(z);
                let q = 1.0 - t * t;
                (q, -2.0 * t * q, -2.0 * q * (1.0 - 3.0 * t * t))
            }
            Self::Sin => {
                let s = libm::sinf(z);
                let c = libm::cosf(z);
                (c, -s, -c)
            }
            Self::SiLU => {
                let p = sigmoid(z);
                let d1 = p * (1.0 - p);
                let one_minus_2p = 1.0 - 2.0 * p;
                let d2 = d1 * one_minus_2p;
                let d3 = d2 * one_minus_2p - 2.0 * d1 * d1;
                (p + z * d1, 2.0 * d1 + z * d2, 3.0 * d2 + z * d3)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum Error {
    Buffer = -1,
    Format = -2,
    Size = -3,
    Numeric = -4,
    State = -5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub inputs: usize,
    pub hidden: usize,
    pub outputs: usize,
    pub layers: usize,
    pub activation: Activation,
}

impl Shape {
    /// Total number of FP32 parameters in the PIN1 layout.
    pub fn parameter_count(self) -> Option<usize> {
        let first = self.hidden.checked_mul(self.inputs.checked_add(1)?)?;
        let mid_each = self.hidden.checked_mul(self.hidden.checked_add(1)?)?;
        let mid = self.layers.checked_sub(1)?.checked_mul(mid_each)?;
        let head = self.outputs.checked_mul(self.hidden.checked_add(1)?)?;
        let total = first.checked_add(mid)?.checked_add(head)?;
        if total <= isize::MAX as usize / 4 {
            Some(total)
        } else {
            None
        }
    }

    /// Total serialized byte length including the 12-byte PIN1 header.
    pub fn byte_len(self) -> Option<usize> {
        self.parameter_count()?
            .checked_mul(4)?
            .checked_add(12)
    }

    /// Number of FP32 floats needed for plain forward inference: `2 * H + O`.
    pub fn workspace_len(self) -> usize {
        2 * self.hidden + self.outputs
    }

    /// Number of FP32 floats needed for single-coordinate 2nd-order forward jet: `6 * H + 3 * O`.
    pub fn jet_workspace_len(self) -> usize {
        6 * self.hidden + 3 * self.outputs
    }

    /// Parameter offset (in floats) where the final linear readout layer starts.
    pub fn readout_offset(self) -> usize {
        self.hidden * (self.inputs + 1) + (self.layers - 1) * self.hidden * (self.hidden + 1)
    }

    /// Parameter count in the final linear readout layer.
    pub fn readout_len(self) -> usize {
        self.outputs * (self.hidden + 1)
    }

    /// Parameter offset (in floats) of hidden layer `l` (`0 <= l < self.layers`).
    pub(crate) fn layer_offset(self, l: usize) -> usize {
        if l == 0 {
            0
        } else {
            self.hidden * (self.inputs + 1) + (l - 1) * self.hidden * (self.hidden + 1)
        }
    }

    /// Input width of hidden layer `l`.
    pub(crate) fn layer_in(self, l: usize) -> usize {
        if l == 0 {
            self.inputs
        } else {
            self.hidden
        }
    }
}

/// Write a freshly initialized `PIN1` model into caller-owned bytes using deterministic
/// xorshift32 Xavier-uniform initialization (or SIREN-like scaling for `Activation::Sin`).
pub fn init_model(shape: Shape, seed: u32, dst: &mut [u8]) -> Result<usize, Error> {
    if !(1..=4096).contains(&shape.inputs)
        || !(1..=4096).contains(&shape.hidden)
        || !(1..=4096).contains(&shape.outputs)
        || !(1..=8).contains(&shape.layers)
    {
        return Err(Error::Format);
    }
    let bytes = shape.byte_len().ok_or(Error::Size)?;
    if dst.len() < bytes {
        return Err(Error::Size);
    }
    let out = &mut dst[..bytes];
    out[..4].copy_from_slice(b"PIN1");
    out[4..6].copy_from_slice(&(shape.inputs as u16).to_le_bytes());
    out[6..8].copy_from_slice(&(shape.hidden as u16).to_le_bytes());
    out[8..10].copy_from_slice(&(shape.outputs as u16).to_le_bytes());
    out[10] = shape.layers as u8;
    out[11] = shape.activation as u8;

    let mut rng = seed.max(1);
    let mut next_unit = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng >> 8) as f32 * (2.0 / 16_777_216.0) - 1.0
    };

    let mut offset = 12;
    // Hidden layers
    for l in 0..shape.layers {
        let fan_in = shape.layer_in(l);
        let fan_out = shape.hidden;
        let bound = match shape.activation {
            Activation::Sin if l == 0 => 2.5 / fan_in as f32,
            Activation::Sin => libm::sqrtf(6.0 / fan_in as f32),
            Activation::Tanh | Activation::SiLU => libm::sqrtf(6.0 / (fan_in + fan_out) as f32),
        };
        for _ in 0..fan_out {
            // Zero bias initialization keeps initial activations well-centered.
            out[offset..offset + 4].copy_from_slice(&0.0f32.to_le_bytes());
            offset += 4;
            for _ in 0..fan_in {
                let w = next_unit() * bound;
                out[offset..offset + 4].copy_from_slice(&w.to_le_bytes());
                offset += 4;
            }
        }
    }
    // Linear readout layer
    let bound = libm::sqrtf(6.0 / (shape.hidden + shape.outputs) as f32);
    for _ in 0..shape.outputs {
        out[offset..offset + 4].copy_from_slice(&0.0f32.to_le_bytes());
        offset += 4;
        for _ in 0..shape.hidden {
            let w = next_unit() * bound;
            out[offset..offset + 4].copy_from_slice(&w.to_le_bytes());
            offset += 4;
        }
    }
    Ok(bytes)
}

/// Borrowed `PIN1` model. All parameter offsets are measured in `f32` elements.
#[derive(Clone, Copy)]
pub struct Model<'a> {
    shape: Shape,
    params: &'a [u8],
}

impl<'a> Model<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() < 12 || &bytes[..4] != b"PIN1" {
            return Err(Error::Format);
        }
        let field = |k: usize| u16::from_le_bytes([bytes[k], bytes[k + 1]]) as usize;
        let (i, h, o) = (field(4), field(6), field(8));
        let l = bytes[10] as usize;
        let activation = Activation::from_u8(bytes[11])?;
        if [i, h, o].iter().any(|n| !(1..=4096).contains(n)) || !(1..=8).contains(&l) {
            return Err(Error::Format);
        }
        let shape = Shape {
            inputs: i,
            hidden: h,
            outputs: o,
            layers: l,
            activation,
        };
        let expected = shape.byte_len().ok_or(Error::Format)?;
        if bytes.len() != expected {
            return Err(Error::Format);
        }
        Ok(Self {
            shape,
            params: &bytes[12..],
        })
    }

    /// Full scan for non-finite coefficients. Call once when loading a model.
    pub fn validate(&self) -> Result<(), Error> {
        if (0..self.parameter_count()).all(|j| self.get(j).is_finite()) {
            Ok(())
        } else {
            Err(Error::Format)
        }
    }

    #[inline]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    #[inline]
    pub fn parameter_count(&self) -> usize {
        self.params.len() / 4
    }

    #[inline]
    pub(crate) fn get(&self, k: usize) -> f32 {
        f32::from_le_bytes(self.params.as_chunks::<4>().0[k])
    }

    #[inline]
    pub(crate) fn dot(&self, mut sum: f32, offset: usize, x: &[f32]) -> f32 {
        let row = &self.params.as_chunks::<4>().0[offset..offset + x.len()];
        for (&bytes, &v) in row.iter().zip(x) {
            sum += f32::from_le_bytes(bytes) * v;
        }
        sum
    }

    #[inline]
    pub(crate) fn add_scaled(&self, offset: usize, scale: f32, dst: &mut [f32]) {
        let row = &self.params.as_chunks::<4>().0[offset..offset + dst.len()];
        for (g, &bytes) in dst.iter_mut().zip(row) {
            *g += f32::from_le_bytes(bytes) * scale;
        }
    }

    /// Plain forward inference: evaluates `u(x)`.
    /// Output slice is borrowed from `work` until `work` is reused.
    pub fn forward<'b>(&self, x: &[f32], work: &'b mut [f32]) -> Result<&'b [f32], Error> {
        let s = self.shape;
        if x.len() != s.inputs || work.len() < s.workspace_len() {
            return Err(Error::Size);
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        let (buf_a, rest) = work.split_at_mut(s.hidden);
        let (buf_b, rest) = rest.split_at_mut(s.hidden);
        let out = &mut rest[..s.outputs];

        // Layer 0 reads from input `x`.
        let stride0 = s.inputs + 1;
        for (j, y) in buf_a.iter_mut().enumerate() {
            let k = j * stride0;
            let z = self.dot(self.get(k), k + 1, x);
            if !z.is_finite() {
                return Err(Error::Numeric);
            }
            *y = s.activation.eval(z);
        }

        let mut cur: &mut [f32] = buf_a;
        let mut nxt: &mut [f32] = buf_b;
        let stride_h = s.hidden + 1;
        for l in 1..s.layers {
            let base = s.layer_offset(l);
            for (j, y) in nxt.iter_mut().enumerate() {
                let k = base + j * stride_h;
                let z = self.dot(self.get(k), k + 1, cur);
                if !z.is_finite() {
                    return Err(Error::Numeric);
                }
                *y = s.activation.eval(z);
            }
            core::mem::swap(&mut cur, &mut nxt);
        }

        let head = s.readout_offset();
        for (j, y) in out.iter_mut().enumerate() {
            let k = head + j * stride_h;
            let v = self.dot(self.get(k), k + 1, cur);
            if !v.is_finite() {
                return Err(Error::Numeric);
            }
            *y = v;
        }
        Ok(out)
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    let e = libm::expf(-x.abs());
    (if x >= 0.0 { 1.0 } else { e }) / (1.0 + e)
}
