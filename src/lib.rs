// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Ergonomic `#![no_std]` Physics-Informed Neural Network (PINN) API for MCUs.
#![no_std]
#![forbid(unsafe_code)]

pub use pinn_core::pde::{self, Pde, PdePoint, PdeTerms, PointKind};
pub use pinn_core::{
    init_model, pinn_apply, pinn_train_data, pinn_train_pde, Activation, Error, Model, Optimizer,
    Shape, TrainConfig, TrainSize, Trainable,
};

/// Single-model inference & derivative evaluator borrowing weights and caller-owned workspace.
pub struct Pinn<'a> {
    model: Model<'a>,
    arena: &'a mut [f32],
}

impl<'a> Pinn<'a> {
    /// Borrow an immutable `PIN1` model and a workspace of at least `shape.workspace_len()` floats
    /// (or `shape.jet_workspace_len()` floats if calling [`Self::jet`] / [`Self::jets_all`]).
    pub fn new(weights: &'a [u8], workspace: &'a mut [f32]) -> Result<Self, Error> {
        let model = Model::from_bytes(weights)?;
        model.validate()?;
        if workspace.len() < model.shape().workspace_len() {
            return Err(Error::Size);
        }
        Ok(Self {
            model,
            arena: workspace,
        })
    }

    #[inline]
    pub fn shape(&self) -> Shape {
        self.model.shape()
    }

    #[inline]
    pub fn model(&self) -> Model<'a> {
        self.model
    }

    /// Evaluate `u(x)` into `y`.
    pub fn eval(&mut self, x: &[f32], y: &mut [f32]) -> Result<(), Error> {
        if y.len() != self.shape().outputs {
            return Err(Error::Size);
        }
        y.copy_from_slice(self.model.forward(x, self.arena)?);
        Ok(())
    }

    /// Evaluate `(u, ∂u/∂x_coord, ∂²u/∂x_coord²)` at `x`.
    /// Requires `workspace.len() >= shape.jet_workspace_len()`.
    pub fn jet(
        &mut self,
        x: &[f32],
        coord: usize,
        u: &mut [f32],
        du: &mut [f32],
        ddu: &mut [f32],
    ) -> Result<(), Error> {
        self.model.forward_jet(x, coord, self.arena, u, du, ddu)
    }

    /// Evaluate `u` and all pure 1st/2nd derivatives `(du, ddu)` across all input coordinates.
    pub fn jets_all(
        &mut self,
        x: &[f32],
        u: &mut [f32],
        du: &mut [f32],
        ddu: &mut [f32],
    ) -> Result<(), Error> {
        self.model.forward_jets_all(x, self.arena, u, du, ddu)
    }
}
