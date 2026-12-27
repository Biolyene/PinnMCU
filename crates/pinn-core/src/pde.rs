// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Built-in PDE / ODE residual definitions with exact analytical cotangents
//! and optional inverse-problem parameter gradients.

use crate::Error;

/// Classic PDE / ODE residual operators for MCU physics-informed learning.
///
/// Every variant computes the residual `r`, weighted squared loss `0.5 * weight * r^2`,
/// exact cotangents `(gu, gdu, gddu)` w.r.t. `(u, ∂u/∂x_k, ∂²u/∂x_k²)`,
/// and exact gradients w.r.t. the operator's physical parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pde {
    /// 1D undamped harmonic oscillator: `u'' + omega^2 * u = 0` (`I = 1, O = 1`, `x = [t]`).
    Harmonic1d { omega: f32 },
    /// 1D damped harmonic oscillator: `u'' + 2 * zeta * omega0 * u' + omega0^2 * u = 0`
    /// (`I = 1, O = 1`, `x = [t]`).
    DampedOscillator { omega0: f32, zeta: f32 },
    /// 1D Poisson equation: `-u_xx - forcing = 0` (`I = 1, O = 1`, `x = [x]`).
    Poisson1d,
    /// 1D linear advection equation: `u_t + c * u_x = 0` (`I = 2, O = 1`, `x = [x, t]`).
    Advection1d { c: f32 },
    /// 1D heat/diffusion equation: `u_t - alpha * u_xx = 0` (`I = 2, O = 1`, `x = [x, t]`).
    Heat1d { alpha: f32 },
    /// 1D viscous Burgers equation: `u_t + u * u_x - nu * u_xx = 0` (`I = 2, O = 1`, `x = [x, t]`).
    Burgers1d { nu: f32 },
}

/// Kind of constraint carried by a single training point in a composite PINN batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PointKind {
    /// Supervised / IC / BC value constraint: `0.5 * weight * (u - target)^2`.
    Value = 0,
    /// 1st-derivative constraint along coordinate `coord`: `0.5 * weight * (∂u/∂x_coord - target)^2`.
    Deriv1 = 1,
    /// 2nd-derivative constraint along coordinate `coord`: `0.5 * weight * (∂²u/∂x_coord² - target)^2`.
    Deriv2 = 2,
    /// PDE collocation residual: `0.5 * weight * r(x, u, u_x, u_xx)^2` (forcing in `target`).
    Residual = 3,
}

/// A single physics or data training point descriptor (zero-copy friendly).
#[derive(Clone, Copy, Debug)]
pub struct PdePoint {
    pub kind: PointKind,
    /// Coordinate index used by `Deriv1` / `Deriv2` (ignored by `Value` / `Residual`).
    pub coord: usize,
    /// Loss weight (>= 0).
    pub weight: f32,
    /// Target value for `Value`/`Deriv1`/`Deriv2`, or forcing `f(x)` for `Poisson1d`.
    pub target: f32,
}

impl PdePoint {
    #[inline]
    pub const fn value(target: f32, weight: f32) -> Self {
        Self {
            kind: PointKind::Value,
            coord: 0,
            weight,
            target,
        }
    }

    #[inline]
    pub const fn deriv1(coord: usize, target: f32, weight: f32) -> Self {
        Self {
            kind: PointKind::Deriv1,
            coord,
            weight,
            target,
        }
    }

    #[inline]
    pub const fn deriv2(coord: usize, target: f32, weight: f32) -> Self {
        Self {
            kind: PointKind::Deriv2,
            coord,
            weight,
            target,
        }
    }

    #[inline]
    pub const fn residual(weight: f32) -> Self {
        Self {
            kind: PointKind::Residual,
            coord: 0,
            weight,
            target: 0.0,
        }
    }

    #[inline]
    pub const fn residual_with_forcing(forcing: f32, weight: f32) -> Self {
        Self {
            kind: PointKind::Residual,
            coord: 0,
            weight,
            target: forcing,
        }
    }
}

/// Breakdown of loss components and optional inverse-problem parameter gradients.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct PdeTerms {
    pub total: f32,
    pub data_loss: f32,
    pub pde_loss: f32,
    /// Gradient of `total` w.r.t. the PDE's first physical parameter (`omega`, `omega0`, `c`, `alpha`, `nu`).
    pub grad_p0: f32,
    /// Gradient of `total` w.r.t. the PDE's second physical parameter (`zeta` for `DampedOscillator`).
    pub grad_p1: f32,
}

impl Pde {
    /// Expected `(inputs, outputs)` for this PDE operator.
    #[inline]
    pub fn dims(self) -> (usize, usize) {
        match self {
            Self::Harmonic1d { .. } | Self::DampedOscillator { .. } | Self::Poisson1d => (1, 1),
            Self::Advection1d { .. } | Self::Heat1d { .. } | Self::Burgers1d { .. } => (2, 1),
        }
    }

    pub fn validate(self) -> Result<(), Error> {
        let ok = match self {
            Self::Harmonic1d { omega } => omega.is_finite(),
            Self::DampedOscillator { omega0, zeta } => omega0.is_finite() && zeta.is_finite(),
            Self::Poisson1d => true,
            Self::Advection1d { c } => c.is_finite(),
            Self::Heat1d { alpha } => alpha.is_finite(),
            Self::Burgers1d { nu } => nu.is_finite(),
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Numeric)
        }
    }

    /// Evaluate residual `r`, weighted loss `0.5 * w * r^2`, exact cotangents into
    /// `(gu, gdu, gddu)` (length `I` for `gdu`/`gddu`), and `(grad_p0, grad_p1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_and_cotangents(
        self,
        weight: f32,
        forcing: f32,
        u: f32,
        du: &[f32],
        ddu: &[f32],
        gu: &mut f32,
        gdu: &mut [f32],
        gddu: &mut [f32],
    ) -> Result<(f32, f32, f32), Error> {
        if !weight.is_finite() || weight < 0.0 || !forcing.is_finite() {
            return Err(Error::Numeric);
        }
        *gu = 0.0;
        gdu.fill(0.0);
        gddu.fill(0.0);
        let (r, gp0_fac, gp1_fac) = match self {
            Self::Harmonic1d { omega } => {
                let r = ddu[0] + omega * omega * u;
                let s = weight * r;
                *gu = s * omega * omega;
                gddu[0] = s;
                (r, 2.0 * omega * u, 0.0)
            }
            Self::DampedOscillator { omega0, zeta } => {
                let r = ddu[0] + 2.0 * zeta * omega0 * du[0] + omega0 * omega0 * u;
                let s = weight * r;
                *gu = s * omega0 * omega0;
                gdu[0] = s * 2.0 * zeta * omega0;
                gddu[0] = s;
                (r, 2.0 * zeta * du[0] + 2.0 * omega0 * u, 2.0 * omega0 * du[0])
            }
            Self::Poisson1d => {
                let r = -ddu[0] - forcing;
                let s = weight * r;
                gddu[0] = -s;
                (r, 0.0, 0.0)
            }
            Self::Advection1d { c } => {
                let r = du[1] + c * du[0];
                let s = weight * r;
                gdu[0] = s * c;
                gdu[1] = s;
                (r, du[0], 0.0)
            }
            Self::Heat1d { alpha } => {
                let r = du[1] - alpha * ddu[0];
                let s = weight * r;
                gdu[1] = s;
                gddu[0] = -s * alpha;
                (r, -ddu[0], 0.0)
            }
            Self::Burgers1d { nu } => {
                let r = du[1] + u * du[0] - nu * ddu[0];
                let s = weight * r;
                *gu = s * du[0];
                gdu[0] = s * u;
                gdu[1] = s;
                gddu[0] = -s * nu;
                (r, -ddu[0], 0.0)
            }
        };
        let loss = 0.5 * weight * r * r;
        let gp0 = weight * r * gp0_fac;
        let gp1 = weight * r * gp1_fac;
        if !loss.is_finite() || !gp0.is_finite() || !gp1.is_finite() {
            return Err(Error::Numeric);
        }
        Ok((loss, gp0, gp1))
    }
}
