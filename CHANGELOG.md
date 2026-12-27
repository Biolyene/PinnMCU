# PinnMCU v0.1.0

- Train FP32 physics-informed networks in caller-owned memory with Rust, C11 or C++11. The Rust API re-exports `pinn-core`. The FFI crate builds a C static archive, avoiding a Rust output name collision with the public crate.
- Evaluate first and pure second partials, backpropagate through derivatives and infer scalar physical parameters for supported equations.
- Run the oscillator, heat and inverse examples on the host. Reproduce the ESP32-S31 comparison with the optional SRAM benchmark.
- Inspect PIN1 models and export C headers using the Python standard library.

The [board data](evidence/) predates the release packaging. The release adds a size guard for invalid cotangent slices, host regression tests, examples and model export checks. The archived timings describe the original S31 runs. No additional board measurements are claimed.
