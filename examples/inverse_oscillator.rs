//! Inverse PINN problem: jointly fit sparse sensor observations of a damped oscillator
//! AND discover the unknown physical parameters (omega0, zeta) using exact `grad_p0`, `grad_p1`.

use pinnmcu::{
    init_model, pinn_train_pde, Activation, Model, Optimizer, Pde, PdePoint, Shape, TrainConfig,
    Trainable,
};

fn exact(t: f32, omega0: f32, zeta: f32) -> f32 {
    let wd = omega0 * (1.0 - zeta * zeta).sqrt();
    (-zeta * omega0 * t).exp() * ((wd * t).cos() + (zeta * omega0 / wd) * (wd * t).sin())
}

fn main() {
    let true_omega0 = 2.0f32;
    let true_zeta = 0.30f32;

    // Initial wrong guesses
    let mut omega0 = 1.2f32;
    let mut zeta = 0.60f32;

    let shape = Shape {
        inputs: 1,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let mut ram = vec![0u8; shape.byte_len().unwrap()];
    init_model(shape, 11, &mut ram).unwrap();

    let mut xs = Vec::new();
    let mut pts = Vec::new();
    // 13 sparse observations across t in [0, 2.0]
    for k in 0..=12 {
        let t = 2.0 * k as f32 / 12.0;
        xs.push(t);
        pts.push(PdePoint::value(exact(t, true_omega0, true_zeta), 10.0 / 13.0));
    }
    // 20 physics collocation points
    for k in 1..=20 {
        xs.push(2.0 * k as f32 / 20.0);
        pts.push(PdePoint::residual(0.5 / 20.0));
    }

    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let sz = Model::from_bytes(&ram).unwrap().train_size(cfg).unwrap();
    let mut persistent = vec![0.0f32; sz.persistent];
    let mut scratch = vec![0.0f32; sz.scratch];

    // Tiny scalar Adam states for (omega0, zeta)
    let (mut m0, mut v0, mut m1, mut v1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut d1, mut d2) = (0.0f32, 0.0f32);

    for step in 0..3000 {
        let pde = Pde::DampedOscillator { omega0, zeta };
        let terms = pinn_train_pde(
            &mut ram,
            pde,
            &xs,
            &pts,
            cfg,
            0.008,
            &mut persistent,
            &mut scratch,
        )
        .unwrap();

        // Update physical parameters after a brief warm-up of the surrogate u(t).
        if step >= 400 {
            d1 = 0.9 * d1 + 0.1;
            d2 = 0.999 * d2 + 0.001;
            m0 = 0.9 * m0 + 0.1 * terms.grad_p0;
            v0 = 0.999 * v0 + 0.001 * terms.grad_p0 * terms.grad_p0;
            m1 = 0.9 * m1 + 0.1 * terms.grad_p1;
            v1 = 0.999 * v1 + 0.001 * terms.grad_p1 * terms.grad_p1;
            omega0 = (omega0 - 0.01 * (m0 / d1) / ((v0 / d2).sqrt() + 1e-8)).clamp(0.1, 10.0);
            zeta = (zeta - 0.01 * (m1 / d1) / ((v1 / d2).sqrt() + 1e-8)).clamp(0.0, 0.99);
        }

        if step % 600 == 0 || step == 2999 {
            println!(
                "step {:4} | loss {:.5e} | omega0={:.4} (true {:.2}) | zeta={:.4} (true {:.2})",
                step, terms.total, omega0, true_omega0, zeta, true_zeta
            );
        }
    }
    assert!((omega0 - true_omega0).abs() < 0.1, "omega0={omega0}");
    assert!((zeta - true_zeta).abs() < 0.1, "zeta={zeta}");
    // Optional host-only reference output for the S31 benchmark.
    if std::env::var_os("PINN_HOST_MODEL").is_some() {
        print!("HOST_PIN1 ");
        for byte in &ram[..] {
            print!("{byte:02x}");
        }
        println!();
    }
}
