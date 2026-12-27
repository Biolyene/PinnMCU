// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Caller-owned buffer training with atomic preflight+commit updates.
//! Mirrors LiquidMCU's `Trainable`, `Optimizer`, `TrainConfig`, and gradient clipping.

use crate::pde::{Pde, PdePoint, PdeTerms, PointKind};
use crate::{Error, Model};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Trainable {
    #[default]
    Full,
    Readout,
    /// Train all hidden layers while keeping the linear readout frozen.
    Cell,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Optimizer {
    #[default]
    Sgd,
    Momentum,
    Adam,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrainConfig {
    pub trainable: Trainable,
    pub optimizer: Optimizer,
    /// Maximum global L2 norm of the selected gradients. Zero disables clipping.
    pub clip: f32,
}

/// All counts are in `f32` elements. `parameters` is included as the prefix of `scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TrainSize {
    pub scratch: usize,
    pub persistent: usize,
    pub parameters: usize,
}

impl Model<'_> {
    pub fn train_size(&self, cfg: TrainConfig) -> Result<TrainSize, Error> {
        if !cfg.clip.is_finite() || cfg.clip < 0.0 {
            return Err(Error::Numeric);
        }
        let s = self.shape;
        let (i, o) = (s.inputs, s.outputs);
        let p = self.parameter_count();
        let head = s.readout_len();
        let parameters = match cfg.trainable {
            Trainable::Full => p,
            Trainable::Readout => head,
            Trainable::Cell => p - head,
        };
        let persistent = match cfg.optimizer {
            Optimizer::Sgd => 0,
            Optimizer::Momentum => parameters,
            Optimizer::Adam => 2 * parameters + 2,
        };
        // Scratch layout:
        //   grad[parameters]
        //   jet_work[6*H + 3*O]
        //   u[O], du[I*O], ddu[I*O]
        //   gu[O], gdu[I*O], gddu[I*O]
        //   back_scratch[jet_back_scratch_len(trainable)]
        let io_triples = o
            .checked_mul(1 + 2 * i)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Size)?;
        let scratch = parameters
            .checked_add(s.jet_workspace_len())
            .and_then(|n| n.checked_add(io_triples))
            .and_then(|n| n.checked_add(self.jet_back_scratch_len(cfg.trainable)))
            .ok_or(Error::Size)?;
        let limit = isize::MAX as usize / 4;
        if scratch > limit || persistent > limit {
            return Err(Error::Size);
        }
        Ok(TrainSize {
            scratch,
            persistent,
            parameters,
        })
    }
}

/// Overflow-safe global L2 gradient norm clipping (same scheme as LiquidMCU).
pub(crate) fn clip_scale(g: &[f32], clip: f32) -> f32 {
    if clip == 0.0 {
        return 1.0;
    }
    let max = g.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    if max == 0.0 {
        return 1.0;
    }
    let sum = g
        .iter()
        .map(|v| {
            let r = v / max;
            r * r
        })
        .sum::<f32>();
    ((clip / max) / libm::sqrtf(sum)).min(1.0)
}

/// Two-pass atomic parameter update (preflight then commit).
pub(crate) fn update(
    weights: &mut [u8],
    grad: &[f32],
    scale: f32,
    lr: f32,
    opt: &mut [f32],
    kind: Optimizer,
) -> Result<(), Error> {
    let n = grad.len();
    let (d1, d2) = if kind == Optimizer::Adam {
        let a = opt[2 * n];
        let b = opt[2 * n + 1];
        if !(0.0..=1.0).contains(&a)
            || !(0.0..=1.0).contains(&b)
            || opt[n..2 * n].iter().any(|&v| v < 0.0)
        {
            return Err(Error::State);
        }
        (0.9 * a + 0.1, 0.999 * b + 0.001)
    } else {
        (1.0, 1.0)
    };
    for commit in [false, true] {
        for (j, bytes) in weights.chunks_exact_mut(4).enumerate() {
            let w = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let g = grad[j] * scale;
            let step = match kind {
                Optimizer::Sgd => g,
                Optimizer::Momentum => {
                    let v = 0.9 * opt[j] + g;
                    if commit {
                        opt[j] = v;
                    }
                    v
                }
                Optimizer::Adam => {
                    let m = 0.9 * opt[j] + 0.1 * g;
                    let v = 0.999 * opt[n + j] + 0.001 * g * g;
                    let vhat = v / d2;
                    if !vhat.is_finite() {
                        return Err(Error::Numeric);
                    }
                    if commit {
                        opt[j] = m;
                        opt[n + j] = v;
                    }
                    (m / d1) / (libm::sqrtf(vhat) + 1e-8)
                }
            };
            let next = w - lr * step;
            if !next.is_finite() {
                return Err(Error::Numeric);
            }
            if commit {
                bytes.copy_from_slice(&next.to_le_bytes());
            }
        }
    }
    if kind == Optimizer::Adam {
        opt[2 * n] = d1;
        opt[2 * n + 1] = d2;
    }
    Ok(())
}

/// Apply a raw gradient vector to a writable RAM copy of a `PIN1` model with preflight validation.
pub fn pinn_apply(blob: &mut [u8], grad: &[f32], lr: f32) -> Result<(), Error> {
    let m = Model::from_bytes(blob)?;
    if m.parameter_count() != grad.len() {
        return Err(Error::Size);
    }
    if !lr.is_finite()
        || lr <= 0.0
        || grad
            .iter()
            .enumerate()
            .any(|(j, &g)| !(m.get(j) - lr * g).is_finite())
    {
        return Err(Error::Numeric);
    }
    for (bytes, &g) in blob[12..].chunks_exact_mut(4).zip(grad) {
        let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        bytes.copy_from_slice(&(v - lr * g).to_le_bytes());
    }
    Ok(())
}

/// Pure supervised MSE step (`0.5 * mean_n sum_o (u_o - y_o)^2`) for a `PIN1` model.
#[allow(clippy::too_many_arguments)]
pub fn pinn_train_data(
    blob: &mut [u8],
    xs: &[f32],
    ys: &[f32],
    cfg: TrainConfig,
    lr: f32,
    persistent: &mut [f32],
    scratch: &mut [f32],
) -> Result<f32, Error> {
    let m = Model::from_bytes(blob)?;
    let s = m.shape();
    let layout = m.train_size(cfg)?;
    let n = if s.inputs > 0 { xs.len() / s.inputs } else { 0 };
    if n == 0 || n * s.inputs != xs.len() || n * s.outputs != ys.len() {
        return Err(Error::Size);
    }
    if persistent.len() != layout.persistent || scratch.len() < layout.scratch {
        return Err(Error::Size);
    }
    if !lr.is_finite()
        || lr <= 0.0
        || persistent.iter().any(|v| !v.is_finite())
        || ys.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Numeric);
    }
    m.validate()?;
    let o = s.outputs;
    let inv_n = 1.0 / n as f32;
    let (grad, rest) = scratch[..layout.scratch].split_at_mut(layout.parameters);
    let (fwd_work, rest) = rest.split_at_mut(s.workspace_len());
    let (gu, back_scratch) = rest.split_at_mut(o);
    grad.fill(0.0);

    let mut loss = 0.0f32;
    for (x, y) in xs.chunks_exact(s.inputs).zip(ys.chunks_exact(o)) {
        let u = m.forward(x, fwd_work)?;
        for j in 0..o {
            let e = u[j] - y[j];
            loss += 0.5 * e * e * inv_n;
            gu[j] = e * inv_n;
        }
        m.accumulate_value_backward(x, gu, cfg.trainable, grad, back_scratch)?;
    }
    if !loss.is_finite() || grad.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numeric);
    }
    let scale = clip_scale(grad, cfg.clip);
    let start = match cfg.trainable {
        Trainable::Readout => s.readout_offset(),
        Trainable::Full | Trainable::Cell => 0,
    };
    update(
        &mut blob[12 + 4 * start..12 + 4 * (start + layout.parameters)],
        grad,
        scale,
        lr,
        persistent,
        cfg.optimizer,
    )?;
    Ok(loss)
}

/// Composite PINN training step over a slice of `Value`, `Deriv1`, `Deriv2`, and `Residual` points.
///
/// The model is updated once atomically at the end of the batch using exact 2nd-order AD.
/// On success:
/// - `scratch[..sizes.parameters]` holds the raw selected parameter gradients.
/// - Returns `PdeTerms` with total, data, and PDE loss plus inverse-problem parameter gradients.
/// On failure:
/// - Model weights and `persistent` remain completely unchanged; discard `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn pinn_train_pde(
    blob: &mut [u8],
    pde: Pde,
    xs: &[f32],
    points: &[PdePoint],
    cfg: TrainConfig,
    lr: f32,
    persistent: &mut [f32],
    scratch: &mut [f32],
) -> Result<PdeTerms, Error> {
    pde.validate()?;
    let m = Model::from_bytes(blob)?;
    let s = m.shape();
    let (pi, po) = pde.dims();
    if s.inputs != pi || s.outputs != po {
        return Err(Error::Format);
    }
    let layout = m.train_size(cfg)?;
    let n = points.len();
    if n == 0 || xs.len() != n * s.inputs {
        return Err(Error::Size);
    }
    if persistent.len() != layout.persistent || scratch.len() < layout.scratch {
        return Err(Error::Size);
    }
    if !lr.is_finite() || lr <= 0.0 || persistent.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numeric);
    }
    m.validate()?;

    let (i, o) = (s.inputs, s.outputs);
    let (grad, rest) = scratch[..layout.scratch].split_at_mut(layout.parameters);
    let (jet_work, rest) = rest.split_at_mut(s.jet_workspace_len());
    let (u, rest) = rest.split_at_mut(o);
    let (du, rest) = rest.split_at_mut(i * o);
    let (ddu, rest) = rest.split_at_mut(i * o);
    let (gu, rest) = rest.split_at_mut(o);
    let (gdu, rest) = rest.split_at_mut(i * o);
    let (gddu, back_scratch) = rest.split_at_mut(i * o);

    grad.fill(0.0);
    let mut terms = PdeTerms::default();
    let zero_u = 0.0f32;

    for (x, pt) in xs.chunks_exact(i).zip(points.iter()) {
        if !pt.weight.is_finite() || pt.weight < 0.0 || !pt.target.is_finite() {
            return Err(Error::Numeric);
        }
        match pt.kind {
            PointKind::Value => {
                m.forward(x, jet_work)?;
                let val = jet_work[s.workspace_len() - 1];
                let e = val - pt.target;
                terms.data_loss += 0.5 * pt.weight * e * e;
                gu[0] = pt.weight * e;
                m.accumulate_value_backward(x, gu, cfg.trainable, grad, back_scratch)?;
            }
            PointKind::Deriv1 => {
                if pt.coord >= i {
                    return Err(Error::Size);
                }
                m.forward_jet(x, pt.coord, jet_work, u, &mut du[..o], &mut ddu[..o])?;
                let e = du[0] - pt.target;
                terms.data_loss += 0.5 * pt.weight * e * e;
                gu[0] = 0.0;
                gdu[0] = pt.weight * e;
                gddu[0] = 0.0;
                m.accumulate_jet_backward(
                    x,
                    pt.coord,
                    gu,
                    &gdu[..o],
                    &gddu[..o],
                    cfg.trainable,
                    grad,
                    back_scratch,
                )?;
            }
            PointKind::Deriv2 => {
                if pt.coord >= i {
                    return Err(Error::Size);
                }
                m.forward_jet(x, pt.coord, jet_work, u, &mut du[..o], &mut ddu[..o])?;
                let e = ddu[0] - pt.target;
                terms.data_loss += 0.5 * pt.weight * e * e;
                gu[0] = 0.0;
                gdu[0] = 0.0;
                gddu[0] = pt.weight * e;
                m.accumulate_jet_backward(
                    x,
                    pt.coord,
                    gu,
                    &gdu[..o],
                    &gddu[..o],
                    cfg.trainable,
                    grad,
                    back_scratch,
                )?;
            }
            PointKind::Residual => {
                m.forward_jets_all(x, jet_work, u, du, ddu)?;
                let (loss, gp0, gp1) = pde.residual_and_cotangents(
                    pt.weight,
                    pt.target,
                    u[0],
                    du,
                    ddu,
                    &mut gu[0],
                    gdu,
                    gddu,
                )?;
                terms.pde_loss += loss;
                terms.grad_p0 += gp0;
                terms.grad_p1 += gp1;
                // Pass `gu` on coord 0 only to avoid double-counting ∂u/∂θ across coordinates.
                for k in 0..i {
                    let g_val = if k == 0 {
                        &gu[..o]
                    } else {
                        core::slice::from_ref(&zero_u)
                    };
                    m.accumulate_jet_backward(
                        x,
                        k,
                        g_val,
                        &gdu[k * o..(k + 1) * o],
                        &gddu[k * o..(k + 1) * o],
                        cfg.trainable,
                        grad,
                        back_scratch,
                    )?;
                }
            }
        }
    }
    terms.total = terms.data_loss + terms.pde_loss;
    if !terms.total.is_finite()
        || !terms.grad_p0.is_finite()
        || !terms.grad_p1.is_finite()
        || grad.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Numeric);
    }
    let scale = clip_scale(grad, cfg.clip);
    let start = match cfg.trainable {
        Trainable::Readout => s.readout_offset(),
        Trainable::Full | Trainable::Cell => 0,
    };
    update(
        &mut blob[12 + 4 * start..12 + 4 * (start + layout.parameters)],
        grad,
        scale,
        lr,
        persistent,
        cfg.optimizer,
    )?;
    Ok(terms)
}
