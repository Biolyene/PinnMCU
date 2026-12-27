//! Solves the 1D Heat / Diffusion Equation with zero interior data points:
//!   u_t - alpha * u_xx = 0,  x in [0, 1], t in [0, 0.5]
//!   IC: u(x, 0) = sin(pi * x),  BC: u(0, t) = u(1, t) = 0

use std::f32::consts::PI;

use pinnmcu::{
    init_model, pinn_train_pde, Activation, Model, Optimizer, Pde, PdePoint, Shape, TrainConfig,
    Trainable,
};

fn exact(x: f32, t: f32, alpha: f32) -> f32 {
    (-alpha * PI * PI * t).exp() * (PI * x).sin()
}

fn main() {
    let alpha = 0.1f32;
    let pde = Pde::Heat1d { alpha };
    let shape = Shape {
        inputs: 2,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let mut ram = vec![0u8; shape.byte_len().unwrap()];
    init_model(shape, 19, &mut ram).unwrap();

    let mut xs = Vec::new();
    let mut pts = Vec::new();
    // 5x5 interior collocation points
    for ix in 1..=5 {
        for it in 1..=5 {
            xs.push(ix as f32 / 6.0);
            xs.push(0.5 * it as f32 / 5.0);
            pts.push(PdePoint::residual(1.0 / 25.0));
        }
    }
    // Initial condition at t = 0
    for ix in 0..=8 {
        let x = ix as f32 / 8.0;
        xs.push(x);
        xs.push(0.0);
        pts.push(PdePoint::value((PI * x).sin(), 2.0 / 9.0));
    }
    // Boundary conditions at x = 0 and x = 1
    for it in 1..=6 {
        let t = 0.5 * it as f32 / 6.0;
        xs.push(0.0);
        xs.push(t);
        pts.push(PdePoint::value(0.0, 2.0 / 12.0));
        xs.push(1.0);
        xs.push(t);
        pts.push(PdePoint::value(0.0, 2.0 / 12.0));
    }

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(&ram).unwrap().train_size(cfg).unwrap();
    let mut persistent = vec![0.0f32; sz.persistent];
    let mut scratch = vec![0.0f32; sz.scratch];
    println!(
        "Heat1D PIN1 {} bytes | params {} | scratch {} f32 | points {}",
        ram.len(),
        sz.parameters,
        sz.scratch,
        pts.len()
    );

    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..2000 {
        let lr = if step < 1000 { 0.015 } else { 0.004 };
        let terms = pinn_train_pde(&mut ram, pde, &xs, &pts, cfg, lr, &mut persistent, &mut scratch)
            .unwrap();
        if step == 0 {
            first = terms.total;
        }
        if step % 400 == 0 || step == 1999 {
            println!(
                "step {:4} | total {:.6e} | data {:.6e} | pde {:.6e}",
                step, terms.total, terms.data_loss, terms.pde_loss
            );
        }
        last = terms.total;
    }

    let m = Model::from_bytes(&ram).unwrap();
    let mut work = vec![0.0f32; shape.workspace_len()];
    let mut mse = 0.0f32;
    let mut max_err = 0.0f32;
    let mut count = 0usize;
    for ix in 0..=10 {
        for it in 0..=10 {
            let x = ix as f32 / 10.0;
            let t = 0.5 * it as f32 / 10.0;
            let pred = m.forward(&[x, t], &mut work).unwrap()[0];
            let err = (pred - exact(x, t, alpha)).abs();
            mse += err * err;
            max_err = max_err.max(err);
            count += 1;
        }
    }
    let rmse = (mse / count as f32).sqrt();
    println!("loss {first:.4e} -> {last:.4e} | vs exact: RMSE={rmse:.5}, max={max_err:.5}");
    assert!(last < first * 1e-2);
    assert!(rmse < 0.05);
    // Optional host-only reference output for the S31 benchmark.
    if std::env::var_os("PINN_HOST_MODEL").is_some() {
        print!("HOST_PIN1 ");
        for byte in &ram[..] {
            print!("{byte:02x}");
        }
        println!();
    }
}
