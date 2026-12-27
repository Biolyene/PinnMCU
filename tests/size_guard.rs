use pinnmcu::{init_model, Activation, Error, Model, Shape, TrainConfig};

#[test]
fn backward_jet_checks_all_cotangents_before_writing() {
    let shape = Shape {
        inputs: 1,
        hidden: 3,
        outputs: 2,
        layers: 1,
        activation: Activation::Tanh,
    };
    let mut blob = vec![0; shape.byte_len().unwrap()];
    init_model(shape, 5, &mut blob).unwrap();
    let model = Model::from_bytes(&blob).unwrap();
    let mut work = vec![42.0; model.train_size(TrainConfig::default()).unwrap().scratch];
    let good = &[0.0, 0.5][..];
    for bad in [&[][..], &[1.0][..], &[1.0, 2.0, 3.0][..]] {
        for (a, b, c) in [(bad, good, good), (good, bad, good), (good, good, bad)] {
            assert_eq!(
                model.backward_jet(&[0.4], 0, a, b, c, &mut work),
                Err(Error::Size)
            );
            assert!(work.iter().all(|x| *x == 42.0));
        }
    }
}
