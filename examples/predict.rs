use pinnmcu::{Error, Pinn};

fn main() -> Result<(), Error> {
    let weights = include_bytes!("../evidence/hard-A-final.pinn");
    let mut work = [0.0; 25];
    let mut net = Pinn::new(weights, &mut work)?;
    let mut output = [0.0];
    for t in [0.0, 0.5, 1.0, 1.5, 2.0] {
        net.eval(&[t], &mut output)?;
        println!("t={t:.1}  u={:.6}", output[0]);
    }
    Ok(())
}
