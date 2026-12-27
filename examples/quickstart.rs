use pinnmcu::{
    init_model, pinn_train_pde, Activation, Error, Model, Optimizer, Pde, PdePoint, Pinn, Shape,
    TrainConfig, Trainable,
};

fn main() -> Result<(), Error> {
    let shape = Shape {
        inputs: 1,
        hidden: 12,
        outputs: 1,
        layers: 2,
        activation: Activation::Tanh,
    };
    let mut blob = [0u8; 784];
    let n = init_model(shape, 7, &mut blob)?;
    let model = &mut blob[..n];
    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        clip: 5.0,
    };
    let size = Model::from_bytes(model)?.train_size(cfg)?;
    let mut state = [0.0; 388];
    let mut scratch = [0.0; 454];
    assert_eq!(
        (size.persistent, size.scratch),
        (state.len(), scratch.len())
    );

    let equation = Pde::DampedOscillator {
        omega0: 2.0,
        zeta: 0.25,
    };
    let mut t = [0.0; 27];
    let mut points = [PdePoint::residual(1.0 / 25.0); 27];
    for i in 0..25 {
        t[i] = 2.0 * (i + 1) as f32 / 25.0;
    }
    points[25] = PdePoint::value(1.0, 10.0);
    points[26] = PdePoint::deriv1(0, 0.0, 4.0);

    for step in 0..2500 {
        let lr = if step < 1200 { 0.01 } else { 0.003 };
        let loss = pinn_train_pde(
            model,
            equation,
            &t,
            &points,
            cfg,
            lr,
            &mut state,
            &mut scratch,
        )?;
        if step == 0 || step == 2499 {
            println!("step {step} loss {:.6e}", loss.total);
        }
    }
    let mut net = Pinn::new(model, &mut scratch)?;
    let (mut u, mut du, mut ddu) = ([0.0], [0.0], [0.0]);
    net.jet(&[1.0], 0, &mut u, &mut du, &mut ddu)?;
    println!("t=1  u={:.6}  du={:.6}  ddu={:.6}", u[0], du[0], ddu[0]);
    Ok(())
}
