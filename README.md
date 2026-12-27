# PinnMCU v0.1.0

English · [简体中文使用教程](README.zh-CN.md) · [MIT license](LICENSE-MIT) · [Cite](CITATION.cff) · [Contribute](CONTRIBUTING.md)

**Train physics-informed neural networks on a microcontroller.** Start with an equation and initial conditions to learn a trajectory. Add a few observations to estimate unknown physical parameters such as damping and natural frequency.

Created by **TEE YOKKY**. The FP32 Rust core runs with `no_std`, caller-owned arrays and no heap. It computes first and pure second derivatives and backpropagates through them. Use [Rust](src/lib.rs), [C11](bindings/c/pinn.h) or [C++11](bindings/cpp/PinnMCU.hpp) for training and inference. The [Python tools](tools/pinn.py) inspect and export models.

## 1. Train a model without a board

Install stable Rust and a native linker. Download and extract the repository, then open a terminal in the directory containing `Cargo.toml`. Tested with Rust 1.98.0. The repository includes [libm 0.2.16](vendor/libm/LICENSE.txt), so the Rust examples can run offline.

```sh
cargo run --locked --offline --profile fast --example quickstart
```

On Windows, install Visual Studio C++ Build Tools for MSVC. If you already use MinGW-w64, put `gcc` and `g++` on PATH and run the following in one PowerShell session. Installing a new Rust target requires internet access.

```powershell
rustup target add x86_64-pc-windows-gnu
$env:CARGO_BUILD_TARGET = "x86_64-pc-windows-gnu"
cargo run --locked --offline --profile fast --example quickstart
```

The [complete example](examples/quickstart.rs) uses fixed-size arrays and runs 2,500 Adam updates. Example output on Windows GNU follows. The last digits may vary by platform.

```text
step 0 loss 5.388604e0
step 2499 loss 6.147229e-5
t=1  u=-0.068419  du=-1.171402  ddu=1.440642
```

At time 1 the network predicts displacement `u`, velocity `du` and acceleration `ddu`. Each loss is measured before its corresponding update. The prediction uses the final weights.

## 2. Understand one training batch

The oscillator satisfies $u''+u'+4u=0$ with initial displacement 1 and velocity 0. The network maps time to displacement. It sees the differential equation and the two initial conditions, with no interior displacement labels.

1. Describe the 1→12→12→1 Tanh network with `Shape`. Call `init_model` and keep exactly the returned number of bytes.
2. Place 25 residual points in (0, 2] using `PdePoint::residual(1.0 / 25.0)`. Append two copies of time zero for the initial conditions below.
3. Query `Model::from_bytes(model)?.train_size(cfg)?`. Zero the Adam state once and keep it between updates. Reuse scratch for inference when training finishes.

This excerpt uses the arrays and configuration from [quickstart.rs](examples/quickstart.rs).

```rust
points[25] = PdePoint::value(1.0, 10.0);
points[26] = PdePoint::deriv1(0, 0.0, 4.0);
for step in 0..2500 {
    let lr = if step < 1200 { 0.01 } else { 0.003 };
    let loss = pinn_train_pde(
        model, equation, &t, &points, cfg, lr, &mut state, &mut scratch,
    )?;
    if step % 500 == 0 {
        println!("{}", loss.total);
    }
}
```

| Example | What it learns | Reference result |
|---|---|---|
| [Oscillator](examples/oscillator.rs) | Displacement from the equation and initial conditions | RMSE ≈ 0.00160 over 51 times |
| [Heat](examples/heat1d.rs) | Temperature from initial and boundary conditions | RMSE ≈ 0.00351 on an 11×11 grid |
| [Inverse oscillator](examples/inverse_oscillator.rs) | Frequency and damping from 13 synthetic observations | ω₀ ≈ 1.9946 and ζ ≈ 0.3001 |

```sh
cargo run --locked --offline --profile fast --example oscillator
cargo run --locked --offline --profile fast --example heat1d
cargo run --locked --offline --profile fast --example inverse_oscillator
```

For the heat equation, flatten inputs as `[x0, t0, x1, t1, ...]`, one constraint per pair. In the inverse example, `pinn_train_pde` updates the network and returns `grad_p0` and `grad_p1`. After 400 warm-up steps the example uses these gradients to update the physical parameters. The [built-in equations](crates/pinn-core/src/pde.rs) also cover undamped oscillation, Poisson, advection and viscous Burgers.

## 3. Use PinnMCU in a Rust application

Place the application and this repository side by side and adjust the local path to match your directory name. Add the dependency to the application's `Cargo.toml`.

```toml
[dependencies]
pinnmcu = { path = "../PinnMCU" }
```

Copy [quickstart.rs](examples/quickstart.rs) into the application's `src/main.rs` and run `cargo run --release` there. Cargo must be able to resolve `libm` for the external project. The vendoring configuration applies within this repository. On bare metal, supply your own entry point and logging.

To try inference from this repository, load the [784-byte model trained on the S31](evidence/hard-A-final.pinn). Expect `u=-0.068419` at `t=1`.

```sh
cargo run --locked --offline --profile fast --example predict
```

[The prediction example](examples/predict.rs) validates the model with `Pinn::new` and calls `eval`. This model needs 25 floats for evaluation or 75 for `jet`. Training requires the 784-byte writable model, 388 floats of Adam state and 454 floats of scratch, totaling 4,152 bytes before sample storage, stack and code. Query sizes again after changing the shape or optimizer.

## 4. Build C and C++ examples and export a model

On Windows x64 with MinGW-w64, build the static library, then compile the [same example](examples/oscillator.c) as C11 and C++11.

```powershell
cargo build --locked --offline --release -p pinn-ffi --target x86_64-pc-windows-gnu
gcc -std=c11 -O2 -Ibindings/c examples/oscillator.c target/x86_64-pc-windows-gnu/release/libpinnmcu.a -lm -o osc_c.exe
g++ -std=c++11 -O2 -Ibindings/c -Ibindings/cpp examples/oscillator.c target/x86_64-pc-windows-gnu/release/libpinnmcu.a -lm -o osc_cpp.exe
./osc_c.exe
./osc_cpp.exe
```

Both should report about `RMSE=0.00159` on a 21-point grid. The C interface accepts 1 to 256 points per batch and reserves stack space for 256 descriptors. Keep the model writable for training, align all buffers and keep writable regions disjoint.

Use Python 3.10 or later with the standard library to inspect a model, generate a header and check the saved board data. On Windows, `py -3.10` can replace `python`.

```sh
python tools/pinn.py inspect evidence/hard-A-final.pinn
python tools/pinn.py header evidence/hard-A-final.pinn -o osc.h --name osc
python tools/verify_evidence.py
```

Look for 193 parameters and zero non-finite values. Include `osc.h` and pass `osc_data` and `OSC_BYTES` to `pinn_forward`. Copy the read-only array to RAM before training. PIN1 stores the network shape and weights. Save optimizer state and inferred physical parameters separately.

## 5. Reproduce the ESP32-S31 experiments

One pass per target on the same 40 MHz board. The S31 initializes the model, computes the derivatives and loss, backpropagates and updates the weights. Times below are training cycles converted to seconds, excluding UART logging and evaluation.

| Experiment | Steps | Software FP | Hardware FP | Speedup |
|---|---:|---:|---:|---:|
| Damped oscillator | 2,500 | 1,063.18 s | 102.70 s | 10.35× |
| Heat equation | 2,000 | 1,868.12 s | 181.76 s | 10.28× |
| Parameter discovery | 3,000 | 1,232.97 s | 120.04 s | 10.27× |
| Total | 7,500 | 4,164.27 s | 404.50 s | **10.29×** |

The two targets and the independent host run produced byte-identical final weights for each task. The speedup applies to these workloads. The loss curves overlap at recorded checkpoints. The inverse experiment used noise-free synthetic observations with true values ω₀=2 and ζ=0.3.

![Loss versus training step for the three S31 experiments](convergence.svg)

The driver uses Windows, MinGW-w64, Python 3.10 and Espressif RISC-V binutils. Install the dependencies, then run the host tests, examples, cross-builds and ELF checks without opening a serial port.

```powershell
rustup target add x86_64-pc-windows-gnu riscv32imac-unknown-none-elf riscv32imafc-unknown-none-elf
py -3.10 -m pip install -r s31-bench/requirements.txt
py -3.10 s31-bench/reproduce.py
```

**Run the following only on an idle S31 that can be reset.** The loader requires a CH343 adapter. Substitute the adapter serial number, known board MAC and actual COM port. This resets the device and replaces the program in SRAM. No flash writes are performed.

```powershell
py -3.10 -m serial.tools.list_ports -v
$env:S31_SERIAL = "<CH343 serial number>"
$env:S31_MAC = "<six colon-separated hex pairs>"
py -3.10 s31-bench/reproduce.py --port COM7
```

Expect three `DONE` lines and one `ALL_DONE` per target. Both targets together took about 76 minutes. New logs go under `runs/`. See [raw evidence](evidence/), [the detailed report in Chinese](S31.zh-CN.md) and [release notes](CHANGELOG.md). Without hardware, run `python tools/verify_evidence.py` for a read-only check.

## 6. Test and troubleshoot

```sh
cargo test --workspace --locked --offline
cargo doc --workspace --locked --offline --no-deps
```

The [tests](tests/) cover derivatives, gradients, optimizers, clipping, invalid inputs and state preservation. For `Error::Size`, check the model length, input and output counts, derivative coordinate and workspace sizes. For `Error::Numeric`, check finite inputs, learning rate and loss weights.

Copyright © 2026 TEE YOKKY. [MIT license](LICENSE-MIT) · [Third-party notices](vendor/libm/LICENSE.txt).
