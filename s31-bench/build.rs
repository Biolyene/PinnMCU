fn main() {
    let target = std::env::var("TARGET").unwrap();
    println!("cargo:rustc-check-cfg=cfg(hard_float)");
    match target.as_str() {
        "riscv32imafc-unknown-none-elf" => println!("cargo:rustc-cfg=hard_float"),
        "riscv32imac-unknown-none-elf" => (),
        _ => panic!("Unsupported target: {target}"),
    }
    println!("cargo:rustc-env=BENCH_TARGET={target}");
    println!("cargo:rustc-link-arg=-Tlink.ld");
    println!("cargo:rerun-if-changed=link.ld");
    println!("cargo:rerun-if-changed=build.rs");
}
