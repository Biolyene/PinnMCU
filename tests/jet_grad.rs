use pinnmcu::{
    init_model, pinn_apply, pinn_train_data, pinn_train_pde, Activation, Error, Model, Optimizer,
    Pde, PdePoint, PointKind, Shape, TrainConfig, Trainable,
};

fn act_f64(act: Activation, z: f64) -> f64 {
    match act {
        Activation::Tanh => z.tanh(),
        Activation::Sin => z.sin(),
        Activation::SiLU => z / (1.0 + (-z).exp()),
    }
}

/// Independent f64 forward pass of a PIN1 network.
fn eval_f64(shape: Shape, w: &[f64], x: &[f64]) -> Vec<f64> {
    let mut cur = x.to_vec();
    let mut p = 0usize;
    for _l in 0..shape.layers {
        let n_in = cur.len();
        let mut nxt = vec![0.0f64; shape.hidden];
        for j in 0..shape.hidden {
            let mut z = w[p];
            for m in 0..n_in {
                z += w[p + 1 + m] * cur[m];
            }
            p += 1 + n_in;
            nxt[j] = act_f64(shape.activation, z);
        }
        cur = nxt;
    }
    let n_in = cur.len();
    let mut out = vec![0.0f64; shape.outputs];
    for j in 0..shape.outputs {
        let mut z = w[p];
        for m in 0..n_in {
            z += w[p + 1 + m] * cur[m];
        }
        p += 1 + n_in;
        out[j] = z;
    }
    assert_eq!(p, w.len());
    out
}

/// Independent f64 finite-difference u, du/dx_k, d^2u/dx_k^2.
fn jet_fd_f64(shape: Shape, w: &[f64], x: &[f64], coord: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let h = 1e-4f64;
    let u0 = eval_f64(shape, w, x);
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    xp[coord] += h;
    xm[coord] -= h;
    let up = eval_f64(shape, w, &xp);
    let um = eval_f64(shape, w, &xm);
    let du: Vec<f64> = up.iter().zip(&um).map(|(a, b)| (a - b) / (2.0 * h)).collect();
    let ddu: Vec<f64> = up
        .iter()
        .zip(&u0)
        .zip(&um)
        .map(|((a, b), c)| (a - 2.0 * b + c) / (h * h))
        .collect();
    (u0, du, ddu)
}

fn make_blob(shape: Shape, seed: u32) -> Vec<u8> {
    let mut buf = vec![0u8; shape.byte_len().unwrap()];
    let n = init_model(shape, seed, &mut buf).unwrap();
    assert_eq!(n, buf.len());
    buf
}

fn blob_weights_f64(blob: &[u8]) -> Vec<f64> {
    blob[12..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect()
}

fn pde_residual_f64(pde: Pde, forcing: f64, u: f64, du: &[f64], ddu: &[f64]) -> f64 {
    match pde {
        Pde::Harmonic1d { omega } => ddu[0] + (omega as f64).powi(2) * u,
        Pde::DampedOscillator { omega0, zeta } => {
            let w0 = omega0 as f64;
            ddu[0] + 2.0 * zeta as f64 * w0 * du[0] + w0 * w0 * u
        }
        Pde::Poisson1d => -ddu[0] - forcing,
        Pde::Advection1d { c } => du[1] + c as f64 * du[0],
        Pde::Heat1d { alpha } => du[1] - alpha as f64 * ddu[0],
        Pde::Burgers1d { nu } => du[1] + u * du[0] - nu as f64 * ddu[0],
    }
}

fn pde_batch_loss_f64(shape: Shape, pde: Pde, w: &[f64], xs: &[f32], pts: &[PdePoint]) -> f64 {
    let mut total = 0.0f64;
    for (x32, pt) in xs.chunks_exact(shape.inputs).zip(pts) {
        let x: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let wt = pt.weight as f64;
        let tgt = pt.target as f64;
        match pt.kind {
            PointKind::Value => {
                let u = eval_f64(shape, w, &x)[0];
                total += 0.5 * wt * (u - tgt).powi(2);
            }
            PointKind::Deriv1 => {
                let (_, du, _) = jet_fd_f64(shape, w, &x, pt.coord);
                total += 0.5 * wt * (du[0] - tgt).powi(2);
            }
            PointKind::Deriv2 => {
                let (_, _, ddu) = jet_fd_f64(shape, w, &x, pt.coord);
                total += 0.5 * wt * (ddu[0] - tgt).powi(2);
            }
            PointKind::Residual => {
                let u = eval_f64(shape, w, &x)[0];
                let mut du = vec![0.0; shape.inputs];
                let mut ddu = vec![0.0; shape.inputs];
                for k in 0..shape.inputs {
                    let (_, d1, d2) = jet_fd_f64(shape, w, &x, k);
                    du[k] = d1[0];
                    ddu[k] = d2[0];
                }
                let r = pde_residual_f64(pde, tgt, u, &du, &ddu);
                total += 0.5 * wt * r * r;
            }
        }
    }
    total
}

#[test]
fn forward_jet_matches_finite_differences() {
    for act in [Activation::Tanh, Activation::Sin, Activation::SiLU] {
        for shape in [
            Shape { inputs: 1, hidden: 4, outputs: 1, layers: 1, activation: act },
            Shape { inputs: 2, hidden: 5, outputs: 3, layers: 2, activation: act },
            Shape { inputs: 3, hidden: 4, outputs: 2, layers: 3, activation: act },
        ] {
            let blob = make_blob(shape, 42);
            let m = Model::from_bytes(&blob).unwrap();
            let w = blob_weights_f64(&blob);
            let x: Vec<f32> = (0..shape.inputs).map(|k| 0.31 - 0.19 * k as f32).collect();
            let xf64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let mut work = vec![0.0f32; shape.jet_workspace_len()];
            let mut u = vec![0.0f32; shape.outputs];
            let mut du = vec![0.0f32; shape.outputs];
            let mut ddu = vec![0.0f32; shape.outputs];
            for coord in 0..shape.inputs {
                m.forward_jet(&x, coord, &mut work, &mut u, &mut du, &mut ddu)
                    .unwrap();
                let (u_ref, du_ref, ddu_ref) = jet_fd_f64(shape, &w, &xf64, coord);
                for o in 0..shape.outputs {
                    assert!(
                        (u[o] as f64 - u_ref[o]).abs() < 1e-5,
                        "u mismatch {shape:?} c={coord} o={o}: {} vs {}",
                        u[o],
                        u_ref[o]
                    );
                    assert!(
                        (du[o] as f64 - du_ref[o]).abs() < 2e-4,
                        "du mismatch {shape:?} c={coord} o={o}: {} vs {}",
                        du[o],
                        du_ref[o]
                    );
                    assert!(
                        (ddu[o] as f64 - ddu_ref[o]).abs() < 2e-3,
                        "ddu mismatch {shape:?} c={coord} o={o}: {} vs {}",
                        ddu[o],
                        ddu_ref[o]
                    );
                }
            }
        }
    }
}

#[test]
fn backward_jet_vjp_matches_finite_differences() {
    for act in [Activation::Tanh, Activation::Sin, Activation::SiLU] {
        for shape in [
            Shape { inputs: 1, hidden: 3, outputs: 1, layers: 1, activation: act },
            Shape { inputs: 2, hidden: 4, outputs: 2, layers: 2, activation: act },
            Shape { inputs: 2, hidden: 3, outputs: 2, layers: 3, activation: act },
        ] {
            let blob = make_blob(shape, 1337);
            let m = Model::from_bytes(&blob).unwrap();
            let mut w = blob_weights_f64(&blob);
            let x: Vec<f32> = (0..shape.inputs).map(|k| 0.25 + 0.17 * k as f32).collect();
            let xf64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let gu: Vec<f32> = (0..shape.outputs).map(|k| 0.7 - 0.3 * k as f32).collect();
            let gdu: Vec<f32> = (0..shape.outputs).map(|k| -0.5 + 0.4 * k as f32).collect();
            let gddu: Vec<f32> = (0..shape.outputs).map(|k| 0.3 + 0.2 * k as f32).collect();
            let sz = m.train_size(TrainConfig::default()).unwrap();
            let mut work = vec![f32::NAN; sz.scratch + 16];
            for coord in 0..shape.inputs {
                let val = m
                    .backward_jet(&x, coord, &gu, &gdu, &gddu, &mut work)
                    .unwrap();
                let obj = |params: &[f64]| {
                    let (u, du, ddu) = jet_fd_f64(shape, params, &xf64, coord);
                    let mut s = 0.0f64;
                    for o in 0..shape.outputs {
                        s += gu[o] as f64 * u[o]
                            + gdu[o] as f64 * du[o]
                            + gddu[o] as f64 * ddu[o];
                    }
                    s
                };
                assert!((val as f64 - obj(&w)).abs() < 2e-3);
                let eps = 1e-4f64;
                for j in 0..w.len() {
                    let old = w[j];
                    w[j] = old + eps;
                    let plus = obj(&w);
                    w[j] = old - eps;
                    let minus = obj(&w);
                    w[j] = old;
                    let num = (plus - minus) / (2.0 * eps);
                    let got = work[j] as f64;
                    assert!(
                        (num - got).abs() < 2e-3 + 2e-3 * num.abs(),
                        "VJP mismatch {shape:?} c={coord} p={j}: num={num} got={got}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_pdes_and_trainable_modes_match_finite_differences() {
    let cases = [
        (Pde::Harmonic1d { omega: 2.1 }, vec![0.2, 0.7, 0.0], vec![
            PdePoint::residual(1.2),
            PdePoint::value(1.0, 2.0),
            PdePoint::deriv1(0, -0.3, 1.5),
        ]),
        (Pde::DampedOscillator { omega0: 1.8, zeta: 0.3 }, vec![0.1, 0.6, 0.0], vec![
            PdePoint::residual(1.0),
            PdePoint::deriv2(0, -0.5, 0.8),
            PdePoint::value(1.0, 1.3),
        ]),
        (Pde::Poisson1d, vec![0.25, 0.75, 0.5], vec![
            PdePoint::residual_with_forcing(2.5, 1.0),
            PdePoint::value(0.0, 1.0),
            PdePoint::deriv1(0, 0.2, 0.7),
        ]),
        (Pde::Advection1d { c: 1.4 }, vec![0.2, 0.3, 0.8, 0.1], vec![
            PdePoint::residual(1.0),
            PdePoint::value(0.4, 1.1),
        ]),
        (Pde::Heat1d { alpha: 0.25 }, vec![0.3, 0.2, 0.7, 0.0], vec![
            PdePoint::residual(1.5),
            PdePoint::value(0.8, 1.0),
        ]),
        (Pde::Burgers1d { nu: 0.1 }, vec![0.4, 0.25, -0.3, 0.15], vec![
            PdePoint::residual(1.3),
            PdePoint::value(-0.2, 1.0),
        ]),
    ];

    for (pde, xs, pts) in cases {
        let (i, o) = pde.dims();
        let shape = Shape {
            inputs: i,
            hidden: 4,
            outputs: o,
            layers: 2,
            activation: Activation::Tanh,
        };
        let base_blob = make_blob(shape, 77);
        let mut w = blob_weights_f64(&base_blob);
        let loss_ref = pde_batch_loss_f64(shape, pde, &w, &xs, &pts);

        let eps = 1e-4;
        let mut num_grad = vec![0.0f64; w.len()];
        for j in 0..w.len() {
            let old = w[j];
            w[j] = old + eps;
            let lp = pde_batch_loss_f64(shape, pde, &w, &xs, &pts);
            w[j] = old - eps;
            let lm = pde_batch_loss_f64(shape, pde, &w, &xs, &pts);
            w[j] = old;
            num_grad[j] = (lp - lm) / (2.0 * eps);
        }

        let head = shape.readout_offset();
        for (trainable, range) in [
            (Trainable::Full, 0..w.len()),
            (Trainable::Readout, head..w.len()),
            (Trainable::Cell, 0..head),
        ] {
            let cfg = TrainConfig {
                trainable,
                optimizer: Optimizer::Sgd,
                clip: 0.0,
            };
            let m = Model::from_bytes(&base_blob).unwrap();
            let sz = m.train_size(cfg).unwrap();
            assert_eq!(sz.parameters, range.len());
            let mut ram = base_blob.clone();
            let mut scratch = vec![f32::NAN; sz.scratch];
            let terms = pinn_train_pde(&mut ram, pde, &xs, &pts, cfg, 1e-4, &mut [], &mut scratch)
                .unwrap();
            assert!(
                (terms.total as f64 - loss_ref).abs() < 3e-3,
                "loss mismatch {pde:?}: {} vs {loss_ref}",
                terms.total
            );
            for (k, (&ng, &gg)) in num_grad[range.clone()].iter().zip(&scratch[..sz.parameters]).enumerate() {
                assert!(
                    (ng - gg as f64).abs() < 3e-3 + 3e-3 * ng.abs(),
                    "grad mismatch {pde:?} {trainable:?} k={k}: num={ng} got={gg}"
                );
            }
            // Frozen region must be byte-for-byte untouched.
            assert_eq!(&ram[..12 + 4 * range.start], &base_blob[..12 + 4 * range.start]);
            assert_eq!(&ram[12 + 4 * range.end..], &base_blob[12 + 4 * range.end..]);

            // Check inverse parameter gradients (grad_p0, grad_p1) on Full pass.
            if trainable == Trainable::Full {
                let peps = 1e-4f32;
                match pde {
                    Pde::Harmonic1d { omega } => {
                        let num = (pde_batch_loss_f64(shape, Pde::Harmonic1d { omega: omega + peps }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::Harmonic1d { omega: omega - peps }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        assert!((num - terms.grad_p0 as f64).abs() < 2e-2);
                    }
                    Pde::DampedOscillator { omega0, zeta } => {
                        let n0 = (pde_batch_loss_f64(shape, Pde::DampedOscillator { omega0: omega0 + peps, zeta }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::DampedOscillator { omega0: omega0 - peps, zeta }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        let n1 = (pde_batch_loss_f64(shape, Pde::DampedOscillator { omega0, zeta: zeta + peps }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::DampedOscillator { omega0, zeta: zeta - peps }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        assert!((n0 - terms.grad_p0 as f64).abs() < 2e-2);
                        assert!((n1 - terms.grad_p1 as f64).abs() < 2e-2);
                    }
                    Pde::Advection1d { c } => {
                        let num = (pde_batch_loss_f64(shape, Pde::Advection1d { c: c + peps }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::Advection1d { c: c - peps }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        assert!((num - terms.grad_p0 as f64).abs() < 2e-2);
                    }
                    Pde::Heat1d { alpha } => {
                        let num = (pde_batch_loss_f64(shape, Pde::Heat1d { alpha: alpha + peps }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::Heat1d { alpha: alpha - peps }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        assert!((num - terms.grad_p0 as f64).abs() < 2e-2);
                    }
                    Pde::Burgers1d { nu } => {
                        let num = (pde_batch_loss_f64(shape, Pde::Burgers1d { nu: nu + peps }, &w, &xs, &pts)
                            - pde_batch_loss_f64(shape, Pde::Burgers1d { nu: nu - peps }, &w, &xs, &pts))
                            / (2.0 * peps as f64);
                        assert!((num - terms.grad_p0 as f64).abs() < 2e-2);
                    }
                    Pde::Poisson1d => {}
                }
            }
        }
    }
}

#[test]
fn optimizers_and_clipping_match_reference() {
    let shape = Shape {
        inputs: 1,
        hidden: 2,
        outputs: 1,
        layers: 1,
        activation: Activation::Tanh,
    };
    for opt in [Optimizer::Sgd, Optimizer::Momentum, Optimizer::Adam] {
        let mut ram = make_blob(shape, 5);
        // Zero readout so initial u(0) = 0, making bias gradient exact.
        let head = 12 + 4 * shape.readout_offset();
        ram[head..].fill(0);
        let cfg = TrainConfig {
            trainable: Trainable::Readout,
            optimizer: opt,
            clip: 0.5,
        };
        let sz = Model::from_bytes(&ram).unwrap().train_size(cfg).unwrap();
        let mut pers = vec![0.0f32; sz.persistent];
        let mut scratch = vec![0.0f32; sz.scratch];
        let (mut bias, mut vel, mut m1, mut m2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (k, &tgt) in [2.0f32, -3.0, 0.1, 1.5].iter().enumerate() {
            pinn_train_data(&mut ram, &[0.0], &[tgt], cfg, 0.05, &mut pers, &mut scratch).unwrap();
            let raw_g = (bias - tgt as f64).abs();
            let g_sign = if bias - tgt as f64 >= 0.0 { 1.0 } else { -1.0 };
            let g = g_sign * raw_g.min(0.5);
            vel = 0.9 * vel + g;
            m1 = 0.9 * m1 + 0.1 * g;
            m2 = 0.999 * m2 + 0.001 * g * g;
            let t = k as i32 + 1;
            let adam = (m1 / (1.0 - 0.9f64.powi(t)))
                / ((m2 / (1.0 - 0.999f64.powi(t))).sqrt() + 1e-8);
            bias -= 0.05
                * match opt {
                    Optimizer::Sgd => g,
                    Optimizer::Momentum => vel,
                    Optimizer::Adam => adam,
                };
            let got = f32::from_le_bytes(ram[head..head + 4].try_into().unwrap()) as f64;
            assert!((got - bias).abs() < 1e-5, "{opt:?} step {k}: {got} vs {bias}");
        }
    }
}

#[test]
fn invalid_calls_preserve_model_and_state() {
    let shape = Shape {
        inputs: 1,
        hidden: 4,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let orig = make_blob(shape, 9);
    let m = Model::from_bytes(&orig).unwrap();
    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 0.0,
    };
    let sz = m.train_size(cfg).unwrap();
    let mut ram = orig.clone();
    let mut pers = vec![0.0f32; sz.persistent];
    let mut scratch = vec![0.0f32; sz.scratch];

    // Wrong PDE dimension
    assert_eq!(
        pinn_train_pde(
            &mut ram,
            Pde::Heat1d { alpha: 0.1 },
            &[0.1],
            &[PdePoint::residual(1.0)],
            cfg,
            0.01,
            &mut pers,
            &mut scratch
        ),
        Err(Error::Format)
    );
    // Negative weight
    assert_eq!(
        pinn_train_pde(
            &mut ram,
            Pde::Harmonic1d { omega: 1.0 },
            &[0.1],
            &[PdePoint::residual(-1.0)],
            cfg,
            0.01,
            &mut pers,
            &mut scratch
        ),
        Err(Error::Numeric)
    );
    // Non-finite gradient in pinn_apply
    let mut bad_grad = vec![0.1f32; m.parameter_count()];
    *bad_grad.last_mut().unwrap() = f32::MAX;
    assert_eq!(pinn_apply(&mut ram, &bad_grad, 2.0), Err(Error::Numeric));
    assert_eq!(ram, orig);
    assert!(pers.iter().all(|&v| v == 0.0));
}
