//! Solves the damped harmonic oscillator with ZERO interior data points (pure physics + IC):
//!   u'' + 2 * zeta * omega0 * u' + omega0^2 * u = 0,   u(0) = 1,   u'(0) = 0
//! on t in [0, 2.0], using a tiny no_std PIN1 model on caller-owned buffers.

use pinnmcu::{
    init_model, pinn_train_pde, Activation, Model, Optimizer, Pde, PdePoint, Shape, TrainConfig,
    Trainable,
};

fn exact(t: f32, omega0: f32, zeta: f32) -> f32 {
    let wd = omega0 * (1.0 - zeta * zeta).sqrt();
    (-zeta * omega0 * t).exp() * ((wd * t).cos() + (zeta * omega0 / wd) * (wd * t).sin())
}

fn main() {
    let omega0 = 2.0f32;
    let zeta = 0.25f32;
    let pde = Pde::DampedOscillator { omega0, zeta };
    let shape = Shape {
        inputs: 1,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let mut ram = [0u8; 4096];
    let nbytes = init_model(shape, 7, &mut ram).unwrap();
    let ram = &mut ram[..nbytes];

    // 25 collocation points + 2 initial conditions (u(0)=1, u'(0)=0)
    const NC: usize = 25;
    let mut xs = [0.0f32; NC + 2];
    let mut pts = [PdePoint::residual(1.0 / NC as f32); NC + 2];
    for k in 0..NC {
        xs[k] = 2.0 * (k + 1) as f32 / NC as f32;
        pts[k] = PdePoint::residual(1.0 / NC as f32);
    }
    xs[NC] = 0.0;
    pts[NC] = PdePoint::value(1.0, 10.0);
    xs[NC + 1] = 0.0;
    pts[NC + 1] = PdePoint::deriv1(0, 0.0, 4.0);

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(ram).unwrap().train_size(cfg).unwrap();
    let mut persistent = vec![0.0f32; sz.persistent];
    let mut scratch = vec![0.0f32; sz.scratch];
    println!(
        "PIN1 {} bytes | params {} | persistent {} f32 | scratch {} f32",
        nbytes, sz.parameters, sz.persistent, sz.scratch
    );

    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..2500 {
        let lr = if step < 1200 { 0.01 } else { 0.003 };
        let terms = pinn_train_pde(ram, pde, &xs, &pts, cfg, lr, &mut persistent, &mut scratch)
            .unwrap();
        if step == 0 {
            first = terms.total;
        }
        if step % 500 == 0 || step == 2499 {
            println!(
                "step {:4} | total {:.6e} | data {:.6e} | pde {:.6e}",
                step, terms.total, terms.data_loss, terms.pde_loss
            );
        }
        last = terms.total;
    }

    let m = Model::from_bytes(ram).unwrap();
    let mut work = vec![0.0f32; shape.workspace_len()];
    let mut mse = 0.0f32;
    let mut max_err = 0.0f32;
    let eval_n = 51;
    for k in 0..eval_n {
        let t = 2.0 * k as f32 / (eval_n - 1) as f32;
        let pred = m.forward(&[t], &mut work).unwrap()[0];
        let err = (pred - exact(t, omega0, zeta)).abs();
        mse += err * err;
        max_err = max_err.max(err);
    }
    let rmse = (mse / eval_n as f32).sqrt();
    println!("loss {first:.4e} -> {last:.4e} | vs exact: RMSE={rmse:.5}, max={max_err:.5}");
    assert!(last < first * 1e-3);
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
