// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Exact 2nd-order forward-jet and reverse-over-jet automatic differentiation for PIN1.
//!
//! For any input point `x` and coordinate index `k`, forward jet propagates:
//!   `a`, `da = ∂a/∂x_k`, `dda = ∂²a/∂x_k²`
//! and reverse-over-jet computes exact parameter gradients of:
//!   `dot(gu, u) + dot(gux, ∂u/∂x_k) + dot(guxx, ∂²u/∂x_k²)`
//! with O(1) memory in batch size and zero heap allocation.

use crate::{Error, Model, Trainable};

impl Model<'_> {
    /// Forward-jet evaluation along a single input coordinate `coord` (`0 <= coord < inputs`).
    /// Writes `u`, `du/dx_coord`, and `d²u/dx_coord²` into caller-supplied slices of length `outputs`.
    pub fn forward_jet(
        &self,
        x: &[f32],
        coord: usize,
        work: &mut [f32],
        u: &mut [f32],
        du: &mut [f32],
        ddu: &mut [f32],
    ) -> Result<(), Error> {
        let s = self.shape;
        if x.len() != s.inputs
            || coord >= s.inputs
            || u.len() != s.outputs
            || du.len() != s.outputs
            || ddu.len() != s.outputs
            || work.len() < s.jet_workspace_len()
        {
            return Err(Error::Size);
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        let h = s.hidden;
        let (a0, rest) = work.split_at_mut(h);
        let (da0, rest) = rest.split_at_mut(h);
        let (dda0, rest) = rest.split_at_mut(h);
        let (a1, rest) = rest.split_at_mut(h);
        let (da1, rest) = rest.split_at_mut(h);
        let (dda1, _) = rest.split_at_mut(h);

        // Layer 0: dx/dx_coord = e_coord, d²x/dx_coord² = 0.
        let stride0 = s.inputs + 1;
        for j in 0..h {
            let k = j * stride0;
            let z = self.dot(self.get(k), k + 1, x);
            let dz = self.get(k + 1 + coord);
            if !z.is_finite() || !dz.is_finite() {
                return Err(Error::Numeric);
            }
            let (s0, s1, s2) = s.activation.eval_jet(z);
            a0[j] = s0;
            da0[j] = s1 * dz;
            dda0[j] = s2 * dz * dz;
        }

        let (mut cur_a, mut nxt_a) = (a0, a1);
        let (mut cur_da, mut nxt_da) = (da0, da1);
        let (mut cur_dda, mut nxt_dda) = (dda0, dda1);
        let stride_h = h + 1;

        for l in 1..s.layers {
            let base = s.layer_offset(l);
            for j in 0..h {
                let k = base + j * stride_h;
                let z = self.dot(self.get(k), k + 1, cur_a);
                let dz = self.dot(0.0, k + 1, cur_da);
                let ddz = self.dot(0.0, k + 1, cur_dda);
                if !z.is_finite() || !dz.is_finite() || !ddz.is_finite() {
                    return Err(Error::Numeric);
                }
                let (s0, s1, s2) = s.activation.eval_jet(z);
                nxt_a[j] = s0;
                nxt_da[j] = s1 * dz;
                nxt_dda[j] = s2 * dz * dz + s1 * ddz;
            }
            core::mem::swap(&mut cur_a, &mut nxt_a);
            core::mem::swap(&mut cur_da, &mut nxt_da);
            core::mem::swap(&mut cur_dda, &mut nxt_dda);
        }

        let head = s.readout_offset();
        for j in 0..s.outputs {
            let k = head + j * stride_h;
            let v = self.dot(self.get(k), k + 1, cur_a);
            let dv = self.dot(0.0, k + 1, cur_da);
            let ddv = self.dot(0.0, k + 1, cur_dda);
            if !v.is_finite() || !dv.is_finite() || !ddv.is_finite() {
                return Err(Error::Numeric);
            }
            u[j] = v;
            du[j] = dv;
            ddu[j] = ddv;
        }
        Ok(())
    }

    /// Evaluate `u` (length `O`), all 1st pure derivatives `du` (`I * O`, coord-major),
    /// and all 2nd pure derivatives `ddu` (`I * O`, coord-major) at point `x`.
    pub fn forward_jets_all(
        &self,
        x: &[f32],
        work: &mut [f32],
        u: &mut [f32],
        du: &mut [f32],
        ddu: &mut [f32],
    ) -> Result<(), Error> {
        let s = self.shape;
        if x.len() != s.inputs
            || u.len() != s.outputs
            || du.len() != s.inputs * s.outputs
            || ddu.len() != s.inputs * s.outputs
            || work.len() < s.jet_workspace_len()
        {
            return Err(Error::Size);
        }
        let o = s.outputs;
        for k in 0..s.inputs {
            self.forward_jet(
                x,
                k,
                work,
                u,
                &mut du[k * o..(k + 1) * o],
                &mut ddu[k * o..(k + 1) * o],
            )?;
        }
        Ok(())
    }

    /// Scratch floats needed for `accumulate_jet_backward` (NOT counting `grad`).
    pub(crate) fn jet_back_scratch_len(&self, trainable: Trainable) -> usize {
        let h = self.shape.hidden;
        if trainable == Trainable::Readout {
            // Two alternating forward-jet buffers `(a, da, dda)` suffice; no tape or reverse pass.
            6 * h
        } else {
            // Pre-activation tape `(z, dz, ddz)` for all L hidden layers
            // + 2 reverse cotangent triples (`cur_g`, `nxt_g`) + 1 cached previous activation triple (`prev_act`).
            3 * self.shape.layers * h + 9 * h
        }
    }

    /// Accumulate exact parameter gradients of:
    ///   `sum_o (gu[o] * u[o] + gdu[o] * ∂u_o/∂x_coord + gddu[o] * ∂²u_o/∂x_coord²)`
    /// into `grad` (sized according to `trainable`).
    ///
    /// Also returns `(u_dot, du_dot, ddu_dot)`? No, caller can use `forward_jet` or `pinn_train_pde`.
    /// This function NEVER clears `grad`; it strictly accumulates into it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_jet_backward(
        &self,
        x: &[f32],
        coord: usize,
        gu: &[f32],
        gdu: &[f32],
        gddu: &[f32],
        trainable: Trainable,
        grad: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), Error> {
        let s = self.shape;
        let (i, h, o, l_count) = (s.inputs, s.hidden, s.outputs, s.layers);
        if x.len() != i
            || coord >= i
            || gu.len() != o
            || gdu.len() != o
            || gddu.len() != o
            || scratch.len() < self.jet_back_scratch_len(trainable)
        {
            return Err(Error::Size);
        }
        if x.iter()
            .chain(gu.iter())
            .chain(gdu.iter())
            .chain(gddu.iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::Numeric);
        }

        // Fast path: readout only — no tape, no reverse pass!
        if trainable == Trainable::Readout {
            let (a0, rest) = scratch.split_at_mut(h);
            let (da0, rest) = rest.split_at_mut(h);
            let (dda0, rest) = rest.split_at_mut(h);
            let (a1, rest) = rest.split_at_mut(h);
            let (da1, rest) = rest.split_at_mut(h);
            let (dda1, _) = rest.split_at_mut(h);

            let stride0 = i + 1;
            for j in 0..h {
                let k = j * stride0;
                let z = self.dot(self.get(k), k + 1, x);
                let dz = self.get(k + 1 + coord);
                if !z.is_finite() || !dz.is_finite() {
                    return Err(Error::Numeric);
                }
                let (s0, s1, s2) = s.activation.eval_jet(z);
                a0[j] = s0;
                da0[j] = s1 * dz;
                dda0[j] = s2 * dz * dz;
            }
            let (mut cur_a, mut nxt_a) = (a0, a1);
            let (mut cur_da, mut nxt_da) = (da0, da1);
            let (mut cur_dda, mut nxt_dda) = (dda0, dda1);
            let stride_h = h + 1;
            for l in 1..l_count {
                let base = s.layer_offset(l);
                for j in 0..h {
                    let k = base + j * stride_h;
                    let z = self.dot(self.get(k), k + 1, cur_a);
                    let dz = self.dot(0.0, k + 1, cur_da);
                    let ddz = self.dot(0.0, k + 1, cur_dda);
                    if !z.is_finite() || !dz.is_finite() || !ddz.is_finite() {
                        return Err(Error::Numeric);
                    }
                    let (s0, s1, s2) = s.activation.eval_jet(z);
                    nxt_a[j] = s0;
                    nxt_da[j] = s1 * dz;
                    nxt_dda[j] = s2 * dz * dz + s1 * ddz;
                }
                core::mem::swap(&mut cur_a, &mut nxt_a);
                core::mem::swap(&mut cur_da, &mut nxt_da);
                core::mem::swap(&mut cur_dda, &mut nxt_dda);
            }
            for (j, row) in grad.chunks_exact_mut(stride_h).enumerate() {
                let (g0, g1, g2) = (gu[j], gdu[j], gddu[j]);
                row[0] += g0;
                for m in 0..h {
                    row[1 + m] += g0 * cur_a[m] + g1 * cur_da[m] + g2 * cur_dda[m];
                }
            }
            return Ok(());
        }

        // Full / Hidden path: store pre-activation jet `(z, dz, ddz)` per hidden layer.
        // Layout in `scratch`:
        //   tape: [l_count * 3 * h]  (per layer: z[h], dz[h], ddz[h])
        //   cur_g: [3 * h]  (ga, gda, gdda)
        //   nxt_g: [3 * h]  (prev_ga, prev_gda, prev_gdda)
        let tape_len = l_count * 3 * h;
        let (tape, rest) = scratch.split_at_mut(tape_len);
        let (mut cur_g, rest) = rest.split_at_mut(3 * h);
        let (mut nxt_g, rest) = rest.split_at_mut(3 * h);
        let (prev_act, _) = rest.split_at_mut(3 * h);

        let stride_h = h + 1;
        let stride0 = i + 1;

        // Forward pass storing `(z, dz, ddz)`. Recompute `cur_a, cur_da, cur_dda` temporarily in `cur_g`.
        {
            let (z_buf, rest0) = tape[..3 * h].split_at_mut(h);
            let (dz_buf, ddz_buf) = rest0.split_at_mut(h);
            let (a_buf, rest_a) = cur_g.split_at_mut(h);
            let (da_buf, dda_buf) = rest_a.split_at_mut(h);
            for j in 0..h {
                let k = j * stride0;
                let z = self.dot(self.get(k), k + 1, x);
                let dz = self.get(k + 1 + coord);
                if !z.is_finite() || !dz.is_finite() {
                    return Err(Error::Numeric);
                }
                z_buf[j] = z;
                dz_buf[j] = dz;
                ddz_buf[j] = 0.0;
                let (s0, s1, s2) = s.activation.eval_jet(z);
                a_buf[j] = s0;
                da_buf[j] = s1 * dz;
                dda_buf[j] = s2 * dz * dz;
            }
        }

        for l in 1..l_count {
            let base = s.layer_offset(l);
            let (z_buf, rest_l) = tape[l * 3 * h..(l + 1) * 3 * h].split_at_mut(h);
            let (dz_buf, ddz_buf) = rest_l.split_at_mut(h);
            let (cur_a, rest_ca) = cur_g.split_at(h);
            let (cur_da, cur_dda) = rest_ca.split_at(h);
            let (nxt_a, rest_na) = nxt_g.split_at_mut(h);
            let (nxt_da, nxt_dda) = rest_na.split_at_mut(h);

            for j in 0..h {
                let k = base + j * stride_h;
                let z = self.dot(self.get(k), k + 1, cur_a);
                let dz = self.dot(0.0, k + 1, cur_da);
                let ddz = self.dot(0.0, k + 1, cur_dda);
                if !z.is_finite() || !dz.is_finite() || !ddz.is_finite() {
                    return Err(Error::Numeric);
                }
                z_buf[j] = z;
                dz_buf[j] = dz;
                ddz_buf[j] = ddz;
                let (s0, s1, s2) = s.activation.eval_jet(z);
                nxt_a[j] = s0;
                nxt_da[j] = s1 * dz;
                nxt_dda[j] = s2 * dz * dz + s1 * ddz;
            }
            cur_g.copy_from_slice(nxt_g);
        }

        // At this point `cur_g` holds the last hidden layer's `(a, da, dda)`.
        // Use `nxt_g` to accumulate cotangents `(ga, gda, gdda)` for the last hidden layer.
        let train_head = trainable != Trainable::Cell;
        let head = s.readout_offset();
        nxt_g.fill(0.0);
        {
            let (last_a, rest_la) = cur_g.split_at(h);
            let (last_da, last_dda) = rest_la.split_at(h);
            let (ga, rest_ga) = nxt_g.split_at_mut(h);
            let (gda, gdda) = rest_ga.split_at_mut(h);
            for j in 0..o {
                let k = head + j * stride_h;
                let (g0, g1, g2) = (gu[j], gdu[j], gddu[j]);
                if train_head {
                    let row = &mut grad[k..k + stride_h];
                    row[0] += g0;
                    for m in 0..h {
                        row[1 + m] += g0 * last_a[m] + g1 * last_da[m] + g2 * last_dda[m];
                    }
                }
                self.add_scaled(k + 1, g0, ga);
                self.add_scaled(k + 1, g1, gda);
                self.add_scaled(k + 1, g2, gdda);
            }
        }
        // Swap so `cur_g` holds cotangents `(ga, gda, gdda)` entering the top hidden layer.
        core::mem::swap(&mut cur_g, &mut nxt_g);

        // Reverse pass through hidden layers `l_count - 1 ..= 0`.
        for l in (0..l_count).rev() {
            let base = s.layer_offset(l);
            let n_in = s.layer_in(l);
            let stride = n_in + 1;

            let (z_buf, rest_l) = tape[l * 3 * h..(l + 1) * 3 * h].split_at(h);
            let (dz_buf, ddz_buf) = rest_l.split_at(h);

            if l > 0 {
                // Precompute previous layer's `(a, da, dda)` ONCE (O(H) activation evals instead of O(H^2)).
                let (prev_z, rest_p) = tape[(l - 1) * 3 * h..l * 3 * h].split_at(h);
                let (prev_dz, prev_ddz) = rest_p.split_at(h);
                let (pa_buf, rest_pa) = prev_act.split_at_mut(h);
                let (pda_buf, pdda_buf) = rest_pa.split_at_mut(h);
                for m in 0..n_in {
                    let (ps0, ps1, ps2) = s.activation.eval_jet(prev_z[m]);
                    let pdz = prev_dz[m];
                    let pddz = prev_ddz[m];
                    pa_buf[m] = ps0;
                    pda_buf[m] = ps1 * pdz;
                    pdda_buf[m] = ps2 * pdz * pdz + ps1 * pddz;
                }

                nxt_g.fill(0.0);
                for j in 0..h {
                    let (s1, s2, s3) = s.activation.eval_derivs(z_buf[j]);
                    let dz = dz_buf[j];
                    let ddz = ddz_buf[j];
                    let gy = cur_g[j];
                    let gdy = cur_g[h + j];
                    let gddy = cur_g[2 * h + j];

                    let gz = gy * s1 + gdy * s2 * dz + gddy * (s3 * dz * dz + s2 * ddz);
                    let gdz = gdy * s1 + 2.0 * gddy * s2 * dz;
                    let gddz = gddy * s1;

                    let k = base + j * stride;
                    let row = &mut grad[k..k + stride];
                    row[0] += gz;

                    for m in 0..n_in {
                        row[1 + m] += gz * pa_buf[m] + gdz * pda_buf[m] + gddz * pdda_buf[m];
                    }
                    let (pga, rest_pg) = nxt_g.split_at_mut(h);
                    let (pgda, pgdda) = rest_pg.split_at_mut(h);
                    self.add_scaled(k + 1, gz, pga);
                    self.add_scaled(k + 1, gdz, pgda);
                    self.add_scaled(k + 1, gddz, pgdda);
                }
                core::mem::swap(&mut cur_g, &mut nxt_g);
            } else {
                // l == 0: input is `(x, e_coord, 0)` — no propagation to input needed!
                for j in 0..h {
                    let (s1, s2, s3) = s.activation.eval_derivs(z_buf[j]);
                    let dz = dz_buf[j];
                    let ddz = ddz_buf[j];
                    let gy = cur_g[j];
                    let gdy = cur_g[h + j];
                    let gddy = cur_g[2 * h + j];

                    let gz = gy * s1 + gdy * s2 * dz + gddy * (s3 * dz * dz + s2 * ddz);
                    let gdz = gdy * s1 + 2.0 * gddy * s2 * dz;

                    let k = base + j * stride;
                    let row = &mut grad[k..k + stride];
                    row[0] += gz;
                    for m in 0..i {
                        row[1 + m] += gz * x[m];
                    }
                    row[1 + coord] += gdz;
                }
            }
        }
        Ok(())
    }

    /// Exact backward pass for plain value-only loss (`sum_o gu[o] * u[o]`).
    /// Much faster than `accumulate_jet_backward` for data / IC / BC points.
    pub(crate) fn accumulate_value_backward(
        &self,
        x: &[f32],
        gu: &[f32],
        trainable: Trainable,
        grad: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), Error> {
        let s = self.shape;
        let (i, h, o, l_count) = (s.inputs, s.hidden, s.outputs, s.layers);
        if x.len() != i || gu.len() != o {
            return Err(Error::Size);
        }
        if x.iter().chain(gu.iter()).any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        if trainable == Trainable::Readout {
            if scratch.len() < 2 * h {
                return Err(Error::Size);
            }
            let (cur, nxt) = scratch[..2 * h].split_at_mut(h);
            let stride0 = i + 1;
            for (j, y) in cur.iter_mut().enumerate() {
                let k = j * stride0;
                let z = self.dot(self.get(k), k + 1, x);
                if !z.is_finite() {
                    return Err(Error::Numeric);
                }
                *y = s.activation.eval(z);
            }
            let stride_h = h + 1;
            let (mut c, mut n) = (cur, nxt);
            for l in 1..l_count {
                let base = s.layer_offset(l);
                for (j, y) in n.iter_mut().enumerate() {
                    let k = base + j * stride_h;
                    let z = self.dot(self.get(k), k + 1, c);
                    if !z.is_finite() {
                        return Err(Error::Numeric);
                    }
                    *y = s.activation.eval(z);
                }
                core::mem::swap(&mut c, &mut n);
            }
            for (j, row) in grad.chunks_exact_mut(stride_h).enumerate() {
                let g0 = gu[j];
                row[0] += g0;
                for m in 0..h {
                    row[1 + m] += g0 * c[m];
                }
            }
            return Ok(());
        }

        if scratch.len() < l_count * 2 * h + 2 * h {
            return Err(Error::Size);
        }
        // Tape stores (z[h], a[h]) per hidden layer for clean fast backprop.
        let (tape, rest) = scratch.split_at_mut(l_count * 2 * h);
        let (mut cur_g, mut nxt_g) = rest[..2 * h].split_at_mut(h);
        let stride0 = i + 1;
        let stride_h = h + 1;

        {
            let (z_buf, a_buf) = tape[..2 * h].split_at_mut(h);
            for j in 0..h {
                let k = j * stride0;
                let z = self.dot(self.get(k), k + 1, x);
                if !z.is_finite() {
                    return Err(Error::Numeric);
                }
                z_buf[j] = z;
                a_buf[j] = s.activation.eval(z);
            }
        }
        for l in 1..l_count {
            let base = s.layer_offset(l);
            let (prev_tape, cur_tape) = tape[(l - 1) * 2 * h..(l + 1) * 2 * h].split_at_mut(2 * h);
            let prev_a = &prev_tape[h..];
            let (z_buf, a_buf) = cur_tape.split_at_mut(h);
            for j in 0..h {
                let k = base + j * stride_h;
                let z = self.dot(self.get(k), k + 1, prev_a);
                if !z.is_finite() {
                    return Err(Error::Numeric);
                }
                z_buf[j] = z;
                a_buf[j] = s.activation.eval(z);
            }
        }

        let train_head = trainable != Trainable::Cell;
        let head = s.readout_offset();
        let last_a = &tape[(l_count - 1) * 2 * h + h..l_count * 2 * h];
        cur_g.fill(0.0);
        for (j, &g0) in gu.iter().enumerate() {
            let k = head + j * stride_h;
            if train_head {
                let row = &mut grad[k..k + stride_h];
                row[0] += g0;
                for m in 0..h {
                    row[1 + m] += g0 * last_a[m];
                }
            }
            self.add_scaled(k + 1, g0, cur_g);
        }

        for l in (0..l_count).rev() {
            let base = s.layer_offset(l);
            let z_buf = &tape[l * 2 * h..l * 2 * h + h];
            if l > 0 {
                let prev_a = &tape[(l - 1) * 2 * h + h..l * 2 * h];
                nxt_g.fill(0.0);
                for j in 0..h {
                    let (s1, _, _) = s.activation.eval_derivs(z_buf[j]);
                    let gz = cur_g[j] * s1;
                    let k = base + j * stride_h;
                    let row = &mut grad[k..k + stride_h];
                    row[0] += gz;
                    for m in 0..h {
                        row[1 + m] += gz * prev_a[m];
                    }
                    self.add_scaled(k + 1, gz, nxt_g);
                }
                core::mem::swap(&mut cur_g, &mut nxt_g);
            } else {
                for j in 0..h {
                    let (s1, _, _) = s.activation.eval_derivs(z_buf[j]);
                    let gz = cur_g[j] * s1;
                    let k = base + j * stride0;
                    let row = &mut grad[k..k + stride0];
                    row[0] += gz;
                    for m in 0..i {
                        row[1 + m] += gz * x[m];
                    }
                }
            }
        }
        Ok(())
    }

    /// Public single-coordinate reverse-over-jet VJP API.
    ///
    /// Computes exact parameter gradients of:
    ///   `sum_o (gu[o] * u[o] + gdu[o] * ∂u_o/∂x_coord + gddu[o] * ∂²u_o/∂x_coord²)`
    /// into `work[..parameter_count()]`, and returns the scalar objective value.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_jet(
        &self,
        x: &[f32],
        coord: usize,
        gu: &[f32],
        gdu: &[f32],
        gddu: &[f32],
        work: &mut [f32],
    ) -> Result<f32, Error> {
        let p = self.parameter_count();
        let o = self.shape.outputs;
        let needed = p
            .checked_add(self.jet_back_scratch_len(Trainable::Full))
            .and_then(|n| n.checked_add(self.shape.jet_workspace_len() + 3 * o))
            .ok_or(Error::Size)?;
        if gu.len() != o || gdu.len() != o || gddu.len() != o || work.len() < needed {
            return Err(Error::Size);
        }
        self.validate()?;
        let (grad, rest) = work.split_at_mut(p);
        grad.fill(0.0);
        let (jet_work, rest) = rest.split_at_mut(self.shape.jet_workspace_len());
        let (u, rest) = rest.split_at_mut(o);
        let (du, rest) = rest.split_at_mut(o);
        let (ddu, back_scratch) = rest.split_at_mut(o);

        self.forward_jet(x, coord, jet_work, u, du, ddu)?;
        let mut val = 0.0f32;
        for j in 0..o {
            val += gu[j] * u[j] + gdu[j] * du[j] + gddu[j] * ddu[j];
        }
        self.accumulate_jet_backward(x, coord, gu, gdu, gddu, Trainable::Full, grad, back_scratch)?;
        if !val.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        Ok(val)
    }
}
